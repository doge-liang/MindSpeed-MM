"""Four-rank full Qwen3-VL/FSDP2 CPU video regression; Gloo exchanges real K/V."""

import argparse
from collections import Counter
from copy import deepcopy
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.nn import functional as F

from dhp_accumulation_smoke import training_args
from dhp_fsdp2_smoke import GlooGatherKV, IGNORE_INDEX, LEARNING_RATE, WORLD_SIZE
from test_qwen_dhp_video import tiny_config
from mindspeed_mm.fsdp.distributed.context_parallel.dhp_runtime import DHPContext, zigzag_indices
from mindspeed_mm.fsdp.models.qwen3vl import modeling_qwen3_vl as qwen
from mindspeed_mm.fsdp.train import train_engine


def gloo_frame_attention(q, k, v, heads, scale, dropout, context, sizes):
    """Same frame boundaries as Ring-TND, dense noncausal SDPA after a test-only all-gather."""
    from mindspeed_mm.fsdp.distributed.context_parallel.communication import kv_all_gather_forward_reduce_scatter_backward

    assert dropout == 0 and heads == q.shape[1]
    totals = sizes.sum(1).tolist()
    max_rows = max(totals)
    pad = (0, 0, 0, 0, 0, 0, 0, max_rows - k.size(0))
    kv = F.pad(torch.stack((k, v), dim=1), pad)
    full = kv_all_gather_forward_reduce_scatter_backward(kv, context.group, dim=0, grad_scale=None)
    by_rank = [
        slot[:n].split(lens.tolist()) for slot, n, lens in zip(full.split(max_rows), totals, sizes)
    ]
    outputs = []
    for query, chunks in zip(q.split(sizes[context.rank].tolist()), zip(*by_rank)):
        keys, values = torch.cat(chunks).unbind(1)
        result = F.scaled_dot_product_attention(query.transpose(0, 1), keys.transpose(0, 1),
                                               values.transpose(0, 1), scale=scale)
        outputs.append(result.transpose(0, 1))
    return torch.cat(outputs)


def gloo_causal_attention(module, query, key, value, attention_mask, scaling, dhp_context, **kwargs):
    """Replace only the Ascend text attention kernel with the dense Gloo equivalent."""
    ctx = dhp_context
    length = query.size(2) * ctx.size
    pos = zigzag_indices(length, ctx, query.device)
    if ctx.size > 1:
        kv = torch.stack([t[0].transpose(0, 1) for t in (key, value)])
        gathered = GlooGatherKV.apply(kv, ctx)
        all_pos = torch.cat([zigzag_indices(length, DHPContext(ctx.group, ctx.ranks, rank), query.device)
                             for rank in range(ctx.size)])
        kv = torch.cat(gathered.unbind(0), dim=1).index_select(1, all_pos.argsort())
        key, value = (t.transpose(0, 1).unsqueeze(0) for t in kv)
    mask = query.new_zeros((len(pos), length))
    mask.masked_fill_(torch.arange(length)[None, :] > pos[:, None], torch.finfo(query.dtype).min)
    return qwen.eager_attention_forward(module, query, key, value, mask[None, None], scaling=scaling)


def create_video_pool(number, lengths, grids):
    ids = torch.zeros((2, max(lengths)), dtype=torch.long)
    mask = torch.zeros_like(ids)
    labels = torch.full_like(ids, IGNORE_INDEX)
    for j, (n, (t, h, w)) in enumerate(zip(lengths, grids)):
        ids[j, :n] = (torch.arange(n) + 7 * (j + 2 * number)) % 100
        mask[j, :n] = 1
        visual_tokens = h * w // 4
        for frame in range(t):
            start = (6 if n >= 24 else 1) + frame * (visual_tokens + 3)
            span = [120] + [123] * visual_tokens + [121]
            ids[j, start:start + len(span)] = torch.tensor(span)
        # Use different global token counts in the two microbatches (2 and 7).
        supervised = 1 if number == 0 else 3 + j
        labels[j, n-supervised:n] = ids[j, n-supervised:n]
    patches = torch.randn(sum(t * h * w for t, h, w in grids), 2 * 3 * 4 * 4)
    return dict(input_ids=ids, attention_mask=mask, labels=labels, sample_ids=torch.arange(2) + 2 * number,
                pixel_values_videos=patches, video_grid_thw=torch.tensor(grids))


def run(last_text, recompute=False, fixed_vision_cp=None):
    # Import after the native package has registered its FSDP2 adapter.
    from torch.distributed.fsdp import fully_shard

    torch.manual_seed(2026)
    model = qwen.Qwen3VLForConditionalGeneration(tiny_config()).train()
    reference = deepcopy(model)
    pools = [create_video_pool(0, (24, 24), [(3, 2, 4), (1, 2, 4)]),
             create_video_pool(1, (36, 12), [(3, 4, 4), (1, 4, 4)])]
    if last_text:
        pool = pools[-1]
        pool.pop("video_grid_thw")
        pool.pop("pixel_values_videos")
        pool["input_ids"].masked_fill_(pool["input_ids"] >= 120, 42)
    valid = [int((p["labels"][:, 1:] != IGNORE_INDEX).sum()) for p in pools]
    assert valid == [2, 7]
    ps = SimpleNamespace(fully_shard_parallel_size=WORLD_SIZE, tensor_parallel_size=1, expert_parallel_size=1,
                         is_cp_enable=lambda: False, is_ulysses_enable=lambda: False, get_dp_group_size=lambda: WORLD_SIZE)
    args = training_args(2, 2, 1)
    args.training.global_batch_size = 4
    args.features.dhp.tokens_per_rank = 16
    args.features.dhp.fixed_vision_cp = fixed_vision_cp
    checkpoint_calls = Counter()
    if recompute:
        from torch.utils.checkpoint import DefaultDeviceType
        from mindspeed_mm.fsdp.features.apply_features import FeaturesApplier
        from mindspeed_mm.fsdp.params.feature_args import FeatureArguments

        def count_calls(name):
            def record(*unused):
                checkpoint_calls[name] += 1
            return record

        model.model.visual.blocks[0].attn.qkv.register_forward_pre_hook(count_calls("vision"))
        model.model.language_model.layers[0].self_attn.q_proj.register_forward_pre_hook(count_calls("language"))
        features = FeatureArguments(recompute=True, recompute_plan={
            "apply_modules": ["model.visual.blocks.{*}", "model.language_model.layers.{*}"],
        })
        args.features.recompute = True
        args.features.recompute_plan = features.recompute_plan
        # CPU tensor-only checkpoint calls otherwise fall back to the accelerator
        # registered by the vendor build, even in a zero-device Gloo run.
        DefaultDeviceType.set_device_type("cpu")
        FeaturesApplier(features).apply_recompute_models(model)
    mesh = init_device_mesh("cpu", (WORLD_SIZE,))
    # Both language and vision each contain independently sharded units.
    for module in [*model.model.visual.blocks, *model.model.visual.deepstack_merger_list, model.model.visual.merger,
                   model.model.visual, model.model.language_model.embed_tokens, *model.model.language_model.layers,
                   model.model.language_model, model.lm_head, model]:
        fully_shard(module, mesh=mesh)
    model.model.language_model.config._attn_implementation = "flash_attention_2"
    optim = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, fused=False, foreach=False)
    ref_optim = torch.optim.SGD(reference.parameters(), lr=LEARNING_RATE, fused=False, foreach=False)
    dense_loss = 0.
    with patch.object(qwen, "get_parallel_state", return_value=ps), \
         patch.object(train_engine, "get_parallel_state", return_value=ps), \
         patch.object(train_engine, "move_to_device", side_effect=lambda b, dtype: b), \
         patch.object(qwen, "_spatial_video_attention", gloo_frame_attention), \
         patch.object(qwen, "ALL_ATTENTION_FUNCTIONS", {"flash_attention_2": gloo_causal_attention}):
        for pool in pools:
            videos = [{} for _ in pool["input_ids"]]
            if "video_grid_thw" in pool:
                sizes = pool["video_grid_thw"].prod(-1).tolist()
                videos = [dict(pixel_values_videos=pixels, video_grid_thw=grid.unsqueeze(0))
                          for pixels, grid in zip(pool["pixel_values_videos"].split(sizes), pool["video_grid_thw"])]
            for j, media in enumerate(videos):
                n = int(pool["attention_mask"][j].sum())
                logits = reference(input_ids=pool["input_ids"][j:j+1, :n],
                                   attention_mask=pool["attention_mask"][j:j+1, :n], use_cache=False, **media).logits
                loss = F.cross_entropy(logits[0, :-1], pool["labels"][j, 1:n],
                                       ignore_index=IGNORE_INDEX, reduction="sum") / sum(valid)
                dense_loss += loss.detach().item()
                loss.backward()
        engine = train_engine.TrainEngine(args, pools, model, optim, None, checkpointer=object())
        metrics = engine.train_step(iter(pools))
    if recompute:
        # A projection inside each checkpoint executes in both forward and backward replay.
        assert checkpoint_calls == {"language": 4, "vision": 2 if last_text else 4}, checkpoint_calls
    torch.testing.assert_close(metrics["loss"], dense_loss, rtol=3e-4, atol=3e-5)
    expected_params = dict(reference.named_parameters())
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter.grad.full_tensor(), expected_params[name].grad, rtol=3e-4, atol=3e-5)
    for name in ("model.visual.patch_embed.proj.weight", "model.visual.merger.linear_fc2.weight",
                 "model.visual.deepstack_merger_list.0.linear_fc2.weight", "model.language_model.layers.0.self_attn.q_proj.weight"):
        assert torch.count_nonzero(expected_params[name].grad).item() > 0, name
    optim.step()
    ref_optim.step()
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter.full_tensor(), expected_params[name], rtol=0, atol=LEARNING_RATE * 3e-5)
    if dist.get_rank() == 0:
        print(f"PASS: tiny Qwen3-VL video, last_text={last_text}, recompute={recompute}, fixed_vision_cp={fixed_vision_cp}, "
              f"recompute_probe_calls={dict(checkpoint_calls)}, real routed TrainEngine + FSDP2, Gloo causal attention, "
              "GA=2, GBS=4, supervised=(2,7), all language/vision gradients and updates match dense", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute-only", action="store_true")
    options = parser.parse_args()
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=timedelta(minutes=3))
    try:
        if dist.get_world_size() != WORLD_SIZE:
            raise ValueError("Run the video regression with four Gloo ranks")
        if not options.recompute_only:
            run(last_text=False)
            run(last_text=True)
            run(last_text=False, fixed_vision_cp=1)
        run(last_text=False, recompute=True)
    finally:
        dist.destroy_process_group()
