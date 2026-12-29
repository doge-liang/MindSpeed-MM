"""Four-rank Ascend NPU FSDP2/DHP accuracy gate for generalized models.

Validates two newly generalized paths on real Ascend 910B3 hardware with native
FSDP2 (`fully_shard`) and MindSpeed-MM NPU FlashAttention / Ring Attention:
  1. Unmodified HuggingFace CausalLM (`LlamaForCausalLM`) via `TextOnlyDHPAdapter`
     and `call_dhp_model` (packed heterogeneous CP + dynamic microbatches).
  2. `Qwen3VLMoeForConditionalGeneration` via `Qwen3VLDHPAdapter(qwen3_vl_moe)`
     with video tokens, mRoPE, DeepStack, `ShardedVisionOwners`, and MoE
     `router_aux_loss_coef` aggregation.
"""

from __future__ import annotations

from contextlib import ExitStack
from copy import deepcopy
import os
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.nn import functional as F
from transformers import CLIPVisionConfig, LlamaConfig, LlamaForCausalLM, LlavaConfig, LlavaForConditionalGeneration
from transformers.models.glm4v_moe.configuration_glm4v_moe import Glm4vMoeConfig
from transformers.models.qwen3_vl_moe.configuration_qwen3_vl_moe import Qwen3VLMoeConfig

from dhp_cost_fixture import router_config
from mindspeed_mm.fsdp.models.glm4_5v.modeling_glm4_5v import Glm4vMoeFSDPForConditionalGeneration
from mindspeed_mm.fsdp.models.qwen3vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeForConditionalGeneration
from mindspeed_mm.fsdp.ops.flash_attn import flash_attn as flash_attn_mod
from mindspeed_mm.fsdp.ops.flash_attn.flash_attn import apply_transformers_attention_patch
from mindspeed_mm.fsdp.train import train_engine
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

IGNORE_INDEX = -100
WORLD_SIZE = 4
LR = 0.05


def _make_engine_args(model_id: str, samples: int, ga: int, tokens_per_rank: int, *,
                      sequence_packing: bool = True, dynamic_microbatches: bool = False,
                      packed_vision_owners: bool = False, aux_coef: float = 0.0):
    dhp = router_config(
        samples,
        enabled=True,
        tokens_per_rank=tokens_per_rank,
        sequence_packing=sequence_packing,
        dynamic_microbatches=dynamic_microbatches,
        packed_vision_owners=packed_vision_owners,
        fixed_vision_cp=1 if packed_vision_owners else None,
        warmup_steps=4,
    )
    return NS(
        features=NS(
            dhp=dhp,
            enable_chunk_loss=False,
            enable_dynamic_chunk_loss=False,
            enable_activation_offload=False,
            recompute=False,
            recompute_plan=NS(apply_modules=[], use_reentrant=False, op_replay_scopes=[]),
            loss_cfg=NS(router_aux_loss_coef=aux_coef),
        ),
        model=NS(model_id=model_id, mtp_num_layers=0),
        data=None,
        parallel=NS(fsdp_plan=NS(param_dtype="bf16", cpu_offload=False, pregather=False)),
        tools=NS(metrics=NS(token_stats=False, token_stats_per_rank=False, grad_norm_per_layer=False)),
        training=NS(
            gradient_accumulation_steps=ga,
            global_batch_size=samples * ga,
            train_epochs=None,
            train_iters=1,
            val_interval=0,
            save=None,
            load=None,
            manual_gc_interval=0,
            clip_grad=0,
            clip_grad_foreach=False,
            log_interval=1,
            lora=NS(enable=False),
        ),
    )


def _run_engine_step(args, model, batches, rank):
    ps = NS(
        fully_shard_parallel_size=WORLD_SIZE,
        tensor_parallel_size=1,
        expert_parallel_size=1,
        get_dp_group_size=lambda: WORLD_SIZE,
        is_cp_enable=lambda: False,
        is_ulysses_enable=lambda: False,
        is_ring_enable=lambda: False,
        is_kvallgather_enable=lambda: False,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, foreach=False, fused=False)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    with ExitStack() as stack:
        stack.enter_context(patch.object(train_engine, "get_parallel_state", return_value=ps))
        stack.enter_context(patch.object(train_engine, "get_time", return_value=0.0))
        stack.enter_context(patch.object(train_engine, "clip_grad_norm", return_value=0.0))
        stack.enter_context(patch.object(train_engine, "report_memory"))
        stack.enter_context(patch.object(train_engine, "prime_cpu_affinity_binding"))
        engine = train_engine.TrainEngine(args, batches, model, optimizer, scheduler, checkpointer=object())
        optimizer.zero_grad(set_to_none=True)
        metrics = engine.train_step(iter(batches))
        grads = {
            name: p.grad.full_tensor().detach().float().clone()
            for name, p in model.named_parameters()
            if p.grad is not None
        }
        optimizer.step()
        updated = {
            name: p.full_tensor().detach().float().clone()
            for name, p in model.named_parameters()
            if name in grads
        }
    return metrics, grads, updated


def verify_generic_hf_causal_lm(device, rank, mesh):
    """Unmodified HuggingFace LlamaForCausalLM with packed heterogeneous CP on NPU."""
    torch.manual_seed(2026)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=512,
        attn_implementation="flash_attention_2",
    )
    model = LlamaForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).train()
    reference = deepcopy(model).train()

    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in model.model.layers:
        fully_shard(layer, mesh=mesh, mp_policy=mp)
    fully_shard(model, mesh=mesh, mp_policy=mp)

    # 6 variable-length samples across 2 chunks (dynamic_microbatches=True, T=48):
    # Forces heterogeneous CP (e.g., CP=2 for len 60 + packed CP=1 groups).
    lengths_all = (60, 36, 28, 22, 18, 16)
    max_len = max(lengths_all)
    ids = torch.zeros((len(lengths_all), max_len), dtype=torch.long)
    labels = torch.full_like(ids, IGNORE_INDEX)
    mask = torch.zeros_like(ids)
    for idx, length in enumerate(lengths_all):
        toks = (torch.arange(length, dtype=torch.long) * 7 + idx * 11 + 3) % cfg.vocab_size
        ids[idx, :length] = toks
        labels[idx, :length] = toks
        mask[idx, :length] = 1
    batches = [
        {
            "input_ids": ids[:3].clone(),
            "labels": labels[:3].clone(),
            "attention_mask": mask[:3].clone(),
            "sample_ids": torch.tensor([0, 1, 2], dtype=torch.long),
        },
        {
            "input_ids": ids[3:].clone(),
            "labels": labels[3:].clone(),
            "attention_mask": mask[3:].clone(),
            "sample_ids": torch.tensor([3, 4, 5], dtype=torch.long),
        },
    ]

    # Dense single-card NPU reference (independent causal samples, same valid_tokens denominator).
    ref_opt = torch.optim.SGD(reference.parameters(), lr=LR, foreach=False, fused=False)
    ref_opt.zero_grad(set_to_none=True)
    valid_tokens = sum(length - 1 for length in lengths_all)
    ref_loss_sum = 0.0
    for idx, length in enumerate(lengths_all):
        x = ids[idx:idx + 1, :length].to(device)
        y = labels[idx, 1:length].to(device)
        out = reference(input_ids=x, use_cache=False)
        loss_s = F.cross_entropy(out.logits[0, :-1].float(), y, ignore_index=IGNORE_INDEX, reduction="sum")
        (loss_s / valid_tokens).backward()
        ref_loss_sum += loss_s.detach().item()
    ref_loss = ref_loss_sum / valid_tokens
    ref_grads = {name: p.grad.detach().float().clone() for name, p in reference.named_parameters() if p.grad is not None}
    ref_opt.step()
    ref_updated = {name: p.detach().float().clone() for name, p in reference.named_parameters() if name in ref_grads}

    args = _make_engine_args(
        "text_only", samples=3, ga=2, tokens_per_rank=48,
        sequence_packing=True, dynamic_microbatches=True,
    )
    metrics, grads, updated = _run_engine_step(args, model, batches, rank)

    loss_err = abs(metrics["loss"] - ref_loss)
    max_grad_err = max((grads[k] - ref_grads[k]).abs().max().item() for k in ref_grads)
    max_param_err = max((updated[k] - ref_updated[k]).abs().max().item() for k in ref_updated)
    assert loss_err < 5e-3, f"Generic CausalLM loss error too high: {loss_err} ({metrics['loss']} vs {ref_loss})"
    assert max_grad_err < 2e-2, f"Generic CausalLM grad error too high: {max_grad_err}"
    assert max_param_err < 2e-2 * LR, f"Generic CausalLM param error too high: {max_param_err}"
    if rank == 0:
        print(
            f"PASS generic HF LlamaForCausalLM (4x910B3 FSDP2+DHP dynamic M packed): "
            f"ref_loss={ref_loss:.6f} dhp_loss={metrics['loss']:.6f} "
            f"loss_abs_err={loss_err:.3e} max_grad_err={max_grad_err:.3e} max_param_err={max_param_err:.3e}",
            flush=True,
        )


def _make_qwen3vl_moe_video_batch(cfg, lengths=(44, 24, 20, 18)):
    max_len = max(lengths)
    ids = torch.zeros((len(lengths), max_len), dtype=torch.long)
    labels = torch.full_like(ids, IGNORE_INDEX)
    mask = torch.zeros_like(ids)
    grids = [(2, 4, 4), (1, 4, 4), (1, 2, 4), (1, 2, 4)]
    patch_dim = cfg.vision_config.in_channels * cfg.vision_config.temporal_patch_size * cfg.vision_config.patch_size ** 2
    for idx, (length, (t, h, w)) in enumerate(zip(lengths, grids, strict=True)):
        toks = (torch.arange(length, dtype=torch.long) * 5 + idx * 9 + 1) % 100
        frame_tokens = (h // cfg.vision_config.spatial_merge_size) * (w // cfg.vision_config.spatial_merge_size)
        pos = 2
        for _ in range(t):
            toks[pos] = cfg.vision_start_token_id
            toks[pos + 1:pos + 1 + frame_tokens] = cfg.video_token_id
            toks[pos + 1 + frame_tokens] = cfg.vision_end_token_id
            pos += frame_tokens + 3
        ids[idx, :length] = toks
        lbl = toks.clone()
        # Supervise non-visual text tokens (realistic caption training).
        lbl[(toks == cfg.video_token_id) | (toks == cfg.vision_start_token_id) | (toks == cfg.vision_end_token_id)] = IGNORE_INDEX
        labels[idx, :length] = lbl
        mask[idx, :length] = 1
    total_patches = sum(t * h * w for t, h, w in grids)
    torch.manual_seed(99)
    pixels = torch.randn((total_patches, patch_dim), dtype=torch.bfloat16) * 0.2
    return {
        "input_ids": ids,
        "labels": labels,
        "attention_mask": mask,
        "sample_ids": torch.arange(len(lengths), dtype=torch.long),
        "video_grid_thw": torch.tensor(grids, dtype=torch.long),
        "pixel_values_videos": pixels,
    }


def _tiny_qwen3vl_moe_config(aux_coef: float = 0.0):
    return Qwen3VLMoeConfig(
        vision_start_token_id=120,
        vision_end_token_id=121,
        image_token_id=122,
        video_token_id=123,
        text_config=dict(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            moe_intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=64,
            num_experts=4,
            num_experts_per_tok=2,
            decoder_sparse_step=1,
            router_aux_loss_coef=aux_coef,
            rope_scaling=dict(rope_type="default", mrope_section=[10, 11, 11]),
            attn_implementation="flash_attention_2",
        ),
        vision_config=dict(
            depth=2,
            hidden_size=128,
            intermediate_size=256,
            num_heads=2,
            in_channels=3,
            patch_size=4,
            temporal_patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=128,
            num_position_embeddings=16,
            deepstack_visual_indexes=[0, 1],
            attn_implementation="flash_attention_2",
        ),
        attn_implementation="flash_attention_2",
    )


def verify_qwen3vl_moe_npu(device, rank, mesh):
    """Qwen3VLMoeForConditionalGeneration on 4x910B3 with video packing, DeepStack & aux_loss."""
    # Part 1: Exact numerical gate vs Dense single-card reference (aux_coef=0.0).
    torch.manual_seed(2026)
    cfg = _tiny_qwen3vl_moe_config(aux_coef=0.0)
    model = Qwen3VLMoeForConditionalGeneration(cfg).to(device=device, dtype=torch.bfloat16).train()
    # Make expert gating well-separated so BF16 rounding does not flip discrete top-k expert choice.
    with torch.no_grad():
        for layer in model.model.language_model.layers:
            layer.mlp.gate.weight.mul_(4.0)
    reference = deepcopy(model).train()

    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for blk in model.model.visual.blocks:
        fully_shard(blk, mesh=mesh, mp_policy=mp)
    fully_shard(model.model.visual, mesh=mesh, mp_policy=mp)
    for layer in model.model.language_model.layers:
        fully_shard(layer, mesh=mesh, mp_policy=mp)
    fully_shard(model, mesh=mesh, mp_policy=mp)

    batch = _make_qwen3vl_moe_video_batch(cfg, lengths=(44, 24, 20, 18))
    grids = batch["video_grid_thw"].tolist()
    offsets = [0]
    for t, h, w in grids:
        offsets.append(offsets[-1] + t * h * w)

    # Dense single-card reference
    ref_opt = torch.optim.SGD(reference.parameters(), lr=LR, foreach=False, fused=False)
    ref_opt.zero_grad(set_to_none=True)
    shifted = batch["labels"][:, 1:].masked_fill(~batch["attention_mask"][:, 1:].bool(), IGNORE_INDEX)
    valid_tokens = int((shifted != IGNORE_INDEX).sum().item())
    ref_loss_sum = 0.0
    ps_dense = NS(is_cp_enable=lambda: False, is_ulysses_enable=lambda: False, is_ring_enable=lambda: False,
                  is_kvallgather_enable=lambda: False, get_ring_group_size=lambda: 1, get_ulysses_group_size=lambda: 1)
    import mindspeed_mm.fsdp.models.qwen3vl_moe.modeling_qwen3_vl_moe as qwen_moe_mod
    with patch.object(qwen_moe_mod, "get_parallel_state", return_value=ps_dense):
        for i in range(len(grids)):
            length = int(batch["attention_mask"][i].sum().item())
            x = batch["input_ids"][i:i + 1, :length].to(device)
            y = batch["labels"][i, 1:length].to(device)
            px = batch["pixel_values_videos"][offsets[i]:offsets[i + 1]].to(device)
            g = batch["video_grid_thw"][i:i + 1].to(device)
            out = reference(input_ids=x, pixel_values_videos=px, video_grid_thw=g, use_cache=False)
            loss_s = F.cross_entropy(out.logits[0, :-1].float(), y, ignore_index=IGNORE_INDEX, reduction="sum")
            (loss_s / valid_tokens).backward()
            ref_loss_sum += loss_s.detach().item()
    ref_loss = ref_loss_sum / valid_tokens
    ref_grads = {name: p.grad.detach().float().clone() for name, p in reference.named_parameters() if p.grad is not None}
    ref_opt.step()
    ref_updated = {name: p.detach().float().clone() for name, p in reference.named_parameters() if name in ref_grads}

    args = _make_engine_args(
        "qwen3_vl_moe", samples=4, ga=1, tokens_per_rank=36,
        sequence_packing=True, dynamic_microbatches=False, packed_vision_owners=True, aux_coef=0.0,
    )
    with patch.object(qwen_moe_mod, "get_parallel_state", return_value=ps_dense):
        metrics, grads, updated = _run_engine_step(args, model, [batch], rank)

    loss_err = abs(metrics["loss"] - ref_loss)
    max_grad_err = max((grads[k] - ref_grads[k]).abs().max().item() for k in ref_grads)
    max_param_err = max((updated[k] - ref_updated[k]).abs().max().item() for k in ref_updated)
    assert loss_err < 5e-3, f"Qwen3-VL-MoE loss error too high: {loss_err} ({metrics['loss']} vs {ref_loss})"
    assert max_grad_err < 5e-2, f"Qwen3-VL-MoE grad error too high: {max_grad_err}"
    assert max_param_err < 5e-2 * LR, f"Qwen3-VL-MoE param error too high: {max_param_err}"
    if rank == 0:
        print(
            f"PASS Qwen3-VL-MoE video+DeepStack+ShardedVisionOwners (4x910B3 FSDP2+DHP, aux=0): "
            f"ref_loss={ref_loss:.6f} dhp_loss={metrics['loss']:.6f} "
            f"loss_abs_err={loss_err:.3e} max_grad_err={max_grad_err:.3e} max_param_err={max_param_err:.3e}",
            flush=True,
        )

    # Part 2: Router auxiliary loss enabled (aux_coef=0.01) end-to-end step on 4x910B3.
    torch.manual_seed(2026)
    cfg_aux = _tiny_qwen3vl_moe_config(aux_coef=0.01)
    model_aux = Qwen3VLMoeForConditionalGeneration(cfg_aux).to(device=device, dtype=torch.bfloat16).train()
    for blk in model_aux.model.visual.blocks:
        fully_shard(blk, mesh=mesh, mp_policy=mp)
    fully_shard(model_aux.model.visual, mesh=mesh, mp_policy=mp)
    for layer in model_aux.model.language_model.layers:
        fully_shard(layer, mesh=mesh, mp_policy=mp)
    fully_shard(model_aux, mesh=mesh, mp_policy=mp)

    args_aux = _make_engine_args(
        "qwen3_vl_moe", samples=4, ga=1, tokens_per_rank=36,
        sequence_packing=True, dynamic_microbatches=False, packed_vision_owners=True, aux_coef=0.01,
    )
    with patch.object(qwen_moe_mod, "get_parallel_state", return_value=ps_dense):
        metrics_aux, grads_aux, _ = _run_engine_step(args_aux, model_aux, [batch], rank)

    assert "lm loss" in metrics_aux and "aux loss" in metrics_aux, metrics_aux
    assert metrics_aux["aux loss"] > 0.0, metrics_aux
    expected_total = metrics_aux["lm loss"] + 0.01 * metrics_aux["aux loss"]
    assert abs(metrics_aux["loss"] - expected_total) < 1e-6, (metrics_aux, expected_total)
    gate_grads = [grads_aux[k] for k in grads_aux if "mlp.gate.weight" in k]
    assert gate_grads and all(torch.isfinite(g).all() and g.abs().max().item() > 0.0 for g in gate_grads)
    if rank == 0:
        print(
            f"PASS Qwen3-VL-MoE router_aux_loss=0.01 (4x910B3 FSDP2+DHP): "
            f"lm_loss={metrics_aux['lm loss']:.6f} aux_loss={metrics_aux['aux loss']:.6f} "
            f"total_loss={metrics_aux['loss']:.6f} gate_grad_max={max(g.abs().max().item() for g in gate_grads):.3e}",
            flush=True,
        )


def verify_hf_llava_image_vlm_npu(device, rank, mesh):
    """Unmodified HF LlavaForConditionalGeneration (CLIP + Llama, 4D images, 1D RoPE, no DeepStack)."""
    torch.manual_seed(2026)
    vision_cfg = CLIPVisionConfig(
        image_size=16,
        patch_size=8,
        num_channels=3,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
    )
    text_cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=512,
        attn_implementation="flash_attention_2",
    )
    cfg = LlavaConfig(
        vision_config=vision_cfg,
        text_config=text_cfg,
        image_token_index=122,
        vision_feature_layer=-1,
        vision_feature_select_strategy="default",
    )
    model = LlavaForConditionalGeneration(cfg).to(device=device, dtype=torch.bfloat16).train()
    # LlavaForConditionalGeneration propagates outer default attn ("sdpa") to sub-configs;
    # keep CLIP on eager/sdpa and enable flash_attention_2 on the Llama decoder for DHP Ring.
    model.model.language_model.config._attn_implementation = "flash_attention_2"
    reference = deepcopy(model).train()

    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    fully_shard(model.model.vision_tower, mesh=mesh, mp_policy=mp)
    fully_shard(model.model.multi_modal_projector, mesh=mesh, mp_policy=mp)
    fully_shard(model.model.language_model.embed_tokens, mesh=mesh, mp_policy=mp)
    for layer in model.model.language_model.layers:
        fully_shard(layer, mesh=mesh, mp_policy=mp)
    fully_shard(model.model.language_model, mesh=mesh, mp_policy=mp)
    fully_shard(model, mesh=mesh, mp_policy=mp)

    # 4 variable-length image-text samples: sample 0 carries 2 images (8 image tokens),
    # samples 1-3 carry 1 image each (4 image tokens). Total 5 images of shape [5, 3, 16, 16].
    lengths = (44, 24, 20, 18)
    images_per_sample = (2, 1, 1, 1)
    tokens_per_image = (16 // 8) ** 2  # 4
    max_len = max(lengths)
    ids = torch.zeros((len(lengths), max_len), dtype=torch.long)
    labels = torch.full_like(ids, IGNORE_INDEX)
    mask = torch.zeros_like(ids)
    for idx, (length, n_img) in enumerate(zip(lengths, images_per_sample, strict=True)):
        toks = (torch.arange(length, dtype=torch.long) * 3 + idx * 7 + 5) % 100
        pos = 2
        for _ in range(n_img):
            toks[pos:pos + tokens_per_image] = cfg.image_token_index
            pos += tokens_per_image + 2
        ids[idx, :length] = toks
        lbl = toks.clone()
        lbl[toks == cfg.image_token_index] = IGNORE_INDEX
        labels[idx, :length] = lbl
        mask[idx, :length] = 1
    torch.manual_seed(77)
    pixels = torch.randn((sum(images_per_sample), 3, 16, 16), dtype=torch.bfloat16) * 0.2
    batch = {
        "input_ids": ids,
        "labels": labels,
        "attention_mask": mask,
        "sample_ids": torch.arange(len(lengths), dtype=torch.long),
        "pixel_values": pixels,
    }

    # Dense single-card NPU reference
    ref_opt = torch.optim.SGD(reference.parameters(), lr=LR, foreach=False, fused=False)
    ref_opt.zero_grad(set_to_none=True)
    shifted = labels[:, 1:].masked_fill(~mask[:, 1:].bool(), IGNORE_INDEX)
    valid_tokens = int((shifted != IGNORE_INDEX).sum().item())
    ref_loss_sum = 0.0
    img_offset = 0
    for idx, (length, n_img) in enumerate(zip(lengths, images_per_sample, strict=True)):
        x = ids[idx:idx + 1, :length].to(device)
        y = labels[idx, 1:length].to(device)
        px = pixels[img_offset:img_offset + n_img].to(device)
        img_offset += n_img
        out = reference(input_ids=x, pixel_values=px, use_cache=False)
        loss_s = F.cross_entropy(out.logits[0, :-1].float(), y, ignore_index=IGNORE_INDEX, reduction="sum")
        (loss_s / valid_tokens).backward()
        ref_loss_sum += loss_s.detach().item()
    ref_loss = ref_loss_sum / valid_tokens
    ref_grads = {name: p.grad.detach().float().clone() for name, p in reference.named_parameters() if p.grad is not None}
    ref_opt.step()
    ref_updated = {name: p.detach().float().clone() for name, p in reference.named_parameters() if name in ref_grads}

    args = _make_engine_args(
        "llava", samples=4, ga=1, tokens_per_rank=36,
        sequence_packing=True, dynamic_microbatches=False, packed_vision_owners=True,
    )
    metrics, grads, updated = _run_engine_step(args, model, [batch], rank)

    loss_err = abs(metrics["loss"] - ref_loss)
    per_param = sorted(
        (((grads[k] - ref_grads[k]).abs().max().item(), k, grads[k].abs().max().item(), ref_grads[k].abs().max().item())
         for k in ref_grads),
        reverse=True,
    )
    max_grad_err = per_param[0][0]
    param_diffs = sorted(
        (((updated[k] - ref_updated[k]).abs().max().item(), k) for k in ref_grads),
        reverse=True,
    )
    max_param_err = param_diffs[0][0]
    assert loss_err < 5e-3, f"LLaVA loss error too high: {loss_err} ({metrics['loss']} vs {ref_loss})"
    assert max_grad_err < 3e-2, f"LLaVA grad error too high: {max_grad_err} worst={per_param[0]}"
    assert max_param_err < 3e-2 * LR, f"LLaVA param error too high: {max_param_err} worst={param_diffs[0]}"
    if rank == 0:
        print(
            f"PASS generic HF LlavaForConditionalGeneration (4x910B3 FSDP2+DHP, 4D images+1D RoPE+ShardedVisionOwners): "
            f"ref_loss={ref_loss:.6f} dhp_loss={metrics['loss']:.6f} "
            f"loss_abs_err={loss_err:.3e} max_grad_err={max_grad_err:.3e} max_param_err={max_param_err:.3e}",
            flush=True,
        )


def verify_glm4v_moe_npu(device, rank, mesh):
    """MindSpeed-MM Glm4vMoeFSDPForConditionalGeneration (no DeepStack, 3D RoPE, MoE) on 4x910B3."""
    import mindspeed_mm.fsdp.models.glm4_5v.modeling_glm4_5v as glm4v_mod
    ps_dense = NS(
        is_cp_enable=lambda: False, is_ulysses_enable=lambda: False, is_ring_enable=lambda: False,
        is_kvallgather_enable=lambda: False, is_ep_enable=lambda: False,
        get_ring_group_size=lambda: 1, get_ulysses_group_size=lambda: 1,
    )
    torch.manual_seed(2026)
    cfg = Glm4vMoeConfig(
        image_token_id=122,
        video_token_id=123,
        image_start_token_id=120,
        image_end_token_id=121,
        video_start_token_id=124,
        video_end_token_id=125,
        text_config=dict(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            moe_intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=64,
            first_k_dense_replace=1,
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            n_group=1,
            topk_group=1,
            use_grouped_expert_matmul=False,
            partial_rotary_factor=0.5,
            rope_scaling=dict(rope_type="default", mrope_section=[4, 6, 6]),
            attn_implementation="flash_attention_2",
        ),
        vision_config=dict(
            depth=2,
            hidden_size=64,
            intermediate_size=128,
            num_heads=2,
            in_channels=3,
            patch_size=4,
            temporal_patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=128,
            image_size=16,
            attn_implementation="eager",
        ),
        attn_implementation="flash_attention_2",
    )
    with patch.object(glm4v_mod, "get_parallel_state", return_value=ps_dense):
        model = Glm4vMoeFSDPForConditionalGeneration(cfg).to(device=device, dtype=torch.bfloat16).train()
        with torch.no_grad():
            for layer in model.model.language_model.layers:
                if hasattr(layer.mlp, "experts"):
                    # Glm4vMoeTextExperts allocates empty 3D expert tensors; initialize deterministically across ranks.
                    torch.nn.init.normal_(layer.mlp.experts.gate_up_proj, mean=0.0, std=0.02)
                    torch.nn.init.normal_(layer.mlp.experts.down_proj, mean=0.0, std=0.02)
                if hasattr(layer.mlp, "gate"):
                    layer.mlp.gate.weight.mul_(4.0)
        reference = deepcopy(model).train()

        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        for blk in model.model.visual.blocks:
            fully_shard(blk, mesh=mesh, mp_policy=mp)
        fully_shard(model.model.visual, mesh=mesh, mp_policy=mp)
        for layer in model.model.language_model.layers:
            fully_shard(layer, mesh=mesh, mp_policy=mp)
        fully_shard(model, mesh=mesh, mp_policy=mp)

        lengths = (44, 24, 20, 18)
        grids = [(1, 4, 4), (1, 4, 4), (1, 2, 4), (1, 2, 4)]
        max_len = max(lengths)
        ids = torch.zeros((len(lengths), max_len), dtype=torch.long)
        labels = torch.full_like(ids, IGNORE_INDEX)
        mask = torch.zeros_like(ids)
        merge = cfg.vision_config.spatial_merge_size
        for idx, (length, (t, h, w)) in enumerate(zip(lengths, grids, strict=True)):
            toks = (torch.arange(length, dtype=torch.long) * 5 + idx * 13 + 2) % 100
            n_vis = t * (h // merge) * (w // merge)
            toks[2] = cfg.image_start_token_id
            toks[3:3 + n_vis] = cfg.image_token_id
            toks[3 + n_vis] = cfg.image_end_token_id
            ids[idx, :length] = toks
            lbl = toks.clone()
            lbl[(toks == cfg.image_token_id) | (toks == cfg.image_start_token_id) | (toks == cfg.image_end_token_id)] = IGNORE_INDEX
            labels[idx, :length] = lbl
            mask[idx, :length] = 1
        patch_dim = cfg.vision_config.in_channels * cfg.vision_config.temporal_patch_size * cfg.vision_config.patch_size ** 2
        torch.manual_seed(88)
        pixels = torch.randn((sum(t * h * w for t, h, w in grids), patch_dim), dtype=torch.bfloat16) * 0.2
        grid_tensor = torch.tensor(grids, dtype=torch.long)
        batch = {
            "input_ids": ids,
            "labels": labels,
            "attention_mask": mask,
            "sample_ids": torch.arange(len(lengths), dtype=torch.long),
            "pixel_values": pixels,
            "image_grid_thw": grid_tensor,
        }

        offsets = [0]
        for t, h, w in grids:
            offsets.append(offsets[-1] + t * h * w)

        ref_opt = torch.optim.SGD(reference.parameters(), lr=LR, foreach=False, fused=False)
        ref_opt.zero_grad(set_to_none=True)
        shifted = labels[:, 1:].masked_fill(~mask[:, 1:].bool(), IGNORE_INDEX)
        valid_tokens = int((shifted != IGNORE_INDEX).sum().item())
        ref_loss_sum = 0.0
        for i in range(len(grids)):
            length = lengths[i]
            x = ids[i:i + 1, :length].to(device)
            y = labels[i, 1:length].to(device)
            px = pixels[offsets[i]:offsets[i + 1]].to(device)
            g = grid_tensor[i:i + 1].to(device)
            out = reference(input_ids=x, pixel_values=px, image_grid_thw=g, use_cache=False)
            loss_s = F.cross_entropy(out.logits[0, :-1].float(), y, ignore_index=IGNORE_INDEX, reduction="sum")
            (loss_s / valid_tokens).backward()
            ref_loss_sum += loss_s.detach().item()
        ref_loss = ref_loss_sum / valid_tokens
        ref_grads = {name: p.grad.detach().float().clone() for name, p in reference.named_parameters() if p.grad is not None}
        ref_opt.step()
        ref_updated = {name: p.detach().float().clone() for name, p in reference.named_parameters() if name in ref_grads}

        args = _make_engine_args(
            "glm4v_moe", samples=4, ga=1, tokens_per_rank=36,
            sequence_packing=True, dynamic_microbatches=False, packed_vision_owners=True,
        )
        metrics, grads, updated = _run_engine_step(args, model, [batch], rank)

    loss_err = abs(metrics["loss"] - ref_loss)
    per_param = sorted(
        (((grads[k] - ref_grads[k]).abs().max().item(), k, grads[k].abs().max().item(), ref_grads[k].abs().max().item())
         for k in ref_grads),
        reverse=True,
    )
    max_grad_err = per_param[0][0]
    param_diffs = sorted(
        (((updated[k] - ref_updated[k]).abs().max().item(), k) for k in ref_grads),
        reverse=True,
    )
    max_param_err = param_diffs[0][0]
    assert loss_err < 5e-3, f"GLM-4.5V loss error too high: {loss_err} ({metrics['loss']} vs {ref_loss})"
    assert max_grad_err < 5e-2, f"GLM-4.5V grad error too high: {max_grad_err} worst={per_param[0]}"
    assert max_param_err < 5e-2 * LR, f"GLM-4.5V param error too high: {max_param_err} worst={param_diffs[0]}"
    if rank == 0:
        print(
            f"PASS MindSpeed-MM Glm4vMoeFSDPForConditionalGeneration (4x910B3 FSDP2+DHP, no DeepStack+3D RoPE+MoE): "
            f"ref_loss={ref_loss:.6f} dhp_loss={metrics['loss']:.6f} "
            f"loss_abs_err={loss_err:.3e} max_grad_err={max_grad_err:.3e} max_param_err={max_param_err:.3e}",
            flush=True,
        )


def main():
    import torch_npu  # noqa: F401
    from mindspeed_mm.fsdp.utils.device import get_torch_device, set_accelerator_compatible

    set_accelerator_compatible(get_torch_device())
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    dist.init_process_group("hccl")
    try:
        assert dist.get_world_size() == WORLD_SIZE
        apply_transformers_attention_patch()
        mesh = init_device_mesh("npu", (WORLD_SIZE,))
        ps_no_cp = NS(
            fully_shard_parallel_size=WORLD_SIZE,
            tensor_parallel_size=1,
            expert_parallel_size=1,
            get_dp_group_size=lambda: WORLD_SIZE,
            is_cp_enable=lambda: False,
            is_ulysses_enable=lambda: False,
            is_ring_enable=lambda: False,
            is_kvallgather_enable=lambda: False,
            get_ring_group_size=lambda: 1,
            get_ulysses_group_size=lambda: 1,
        )
        with patch.object(flash_attn_mod, "get_parallel_state", return_value=ps_no_cp):
            verify_generic_hf_causal_lm(device, rank, mesh)
            verify_qwen3vl_moe_npu(device, rank, mesh)
            verify_glm4v_moe_npu(device, rank, mesh)
            verify_hf_llava_image_vlm_npu(device, rank, mesh)
        dist.barrier()
        if rank == 0:
            print("DHP_GENERALIZATION_NPU_GATE_PASS", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
