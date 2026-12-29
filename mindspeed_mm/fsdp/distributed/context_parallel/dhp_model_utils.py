# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Reusable model-side DHP helpers for Vision towers, Decoders, and CausalLMs."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from itertools import accumulate
from threading import Lock
from typing import Callable, Optional

import torch
import torch.nn.functional as F

from mindspeed_mm.fsdp.distributed.context_parallel.communication import (
    packed_data_gather_forward_split_backward,
)
from mindspeed_mm.fsdp.distributed.context_parallel.dhp_runtime import DHPContext, packed_zigzag_indices
from mindspeed_mm.fsdp.distributed.context_parallel.fixed_vision import (
    VisionTransfer,
    apply_cp1_leader_vjp,
    transfer_vision_levels,
)
from mindspeed_mm.fsdp.utils.device import IS_NPU_AVAILABLE


@dataclass(frozen=True)
class DHPVisionGridPlan:
    idx_tensor: torch.Tensor
    weight_tensor: torch.Tensor
    hw_splits: tuple[int, ...]
    rot_pos_ids: torch.Tensor
    max_hw: int
    cu_seqlens: torch.Tensor
    sequence_lengths: torch.Tensor


@dataclass(frozen=True)
class DHPDecoderState:
    inputs_embeds: torch.Tensor
    position_ids: torch.Tensor
    text_position_ids: torch.Tensor
    cache_position: torch.Tensor
    deepstack_visual_embeds: Optional[list[torch.Tensor]]
    local_visual_positions: Optional[torch.Tensor]
    local_indices: Optional[torch.Tensor]


_DHP_VIT_GRID_CACHE: dict = {}
_DHP_VIT_GRID_CACHE_LOCK = Lock()
_SUPPORTS_DHP_CONTEXT_CACHE: dict[type, bool] = {}


def dhp_vit_grid_plan(
    device,
    pos_embed_dtype,
    num_grid_per_side: int,
    spatial_merge_size: int,
    grid_tuples: tuple[tuple[int, int, int], ...],
    *,
    cache: dict | None = None,
) -> DHPVisionGridPlan:
    """Cache host-derived ViT interpolation indices, rotary coords, and cu_seqlens."""
    store = _DHP_VIT_GRID_CACHE if cache is None else cache
    key = (device, pos_embed_dtype, num_grid_per_side, spatial_merge_size, grid_tuples, bool(IS_NPU_AVAILABLE))
    plan = store.get(key)
    if plan is not None:
        return plan

    indices, weights, coordinates = [], [], []
    merge_size = spatial_merge_size
    # A plan first cached during inference can also be used during training.
    with torch.inference_mode(False):
        for t, h, w in grid_tuples:
            h_idxs = torch.linspace(0, num_grid_per_side - 1, h, dtype=torch.float32, device="cpu")
            w_idxs = torch.linspace(0, num_grid_per_side - 1, w, dtype=torch.float32, device="cpu")
            h_floor = h_idxs.int()
            w_floor = w_idxs.int()
            h_ceil = (h_floor + 1).clip(max=num_grid_per_side - 1)
            w_ceil = (w_floor + 1).clip(max=num_grid_per_side - 1)
            dh = h_idxs - h_floor
            dw = w_idxs - w_floor
            base_h = h_floor * num_grid_per_side
            base_h_ceil = h_ceil * num_grid_per_side
            indices.append(torch.stack([
                (base_h[None].T + w_floor[None]).flatten(),
                (base_h[None].T + w_ceil[None]).flatten(),
                (base_h_ceil[None].T + w_floor[None]).flatten(),
                (base_h_ceil[None].T + w_ceil[None]).flatten(),
            ]))
            weights.append(torch.stack([
                ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
                ((1 - dh)[None].T * dw[None]).flatten(),
                (dh[None].T * (1 - dw)[None]).flatten(),
                (dh[None].T * dw[None]).flatten(),
            ]))

            merged_h, merged_w = h // merge_size, w // merge_size
            block_rows = torch.arange(merged_h, device="cpu")
            block_cols = torch.arange(merged_w, device="cpu")
            intra_row = torch.arange(merge_size, device="cpu")
            intra_col = torch.arange(merge_size, device="cpu")
            row_idx = (block_rows[:, None, None, None] * merge_size + intra_row[None, None, :, None]).expand(
                merged_h, merged_w, merge_size, merge_size
            ).reshape(-1)
            col_idx = (block_cols[None, :, None, None] * merge_size + intra_col[None, None, None, :]).expand(
                merged_h, merged_w, merge_size, merge_size
            ).reshape(-1)
            coordinates.append(torch.stack((row_idx, col_idx), dim=-1).repeat(t, 1))

        frame_lens = [h * w for t, h, w in grid_tuples for _ in range(t)]
        cu_seqlens_cpu = torch.tensor([0, *accumulate(frame_lens)], dtype=torch.int32, device="cpu")
        plan = DHPVisionGridPlan(
            idx_tensor=torch.cat(indices, dim=1).to(dtype=torch.long).to(device=device),
            weight_tensor=torch.cat(weights, dim=1).to(dtype=pos_embed_dtype).to(device=device),
            hw_splits=tuple(h * w for _, h, w in grid_tuples),
            rot_pos_ids=torch.cat(coordinates).to(device=device),
            max_hw=max(max(h, w) for _, h, w in grid_tuples),
            cu_seqlens=cu_seqlens_cpu if IS_NPU_AVAILABLE else cu_seqlens_cpu.to(device=device),
            sequence_lengths=torch.tensor(frame_lens, dtype=torch.int64, device="cpu"),
        )
    with _DHP_VIT_GRID_CACHE_LOCK:
        plan = store.setdefault(key, plan)
        if len(store) > 256:
            del store[next(iter(store))]
    return plan


def dhp_vision_pos_and_rotary(visual, hidden_states: torch.Tensor, dhp_grid_thw, *, cache: dict | None = None):
    """Apply cached ViT positional interpolation and rotary coordinates for Qwen-style ViTs."""
    plan = dhp_vit_grid_plan(
        hidden_states.device,
        visual.pos_embed.weight.dtype,
        visual.num_grid_per_side,
        visual.spatial_merge_size,
        dhp_grid_thw,
        cache=cache,
    )
    pos_embeds = visual.pos_embed(plan.idx_tensor) * plan.weight_tensor[:, :, None]
    patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]
    merge_size = visual.config.spatial_merge_size
    if len(dhp_grid_thw) == 1:
        t, h, w = dhp_grid_thw[0]
        pos_embeds = (
            patch_pos_embeds.repeat(t, 1)
            .view(t, h // merge_size, merge_size, w // merge_size, merge_size, -1)
            .permute(0, 1, 3, 2, 4, 5)
            .flatten(0, 4)
        )
    else:
        chunks = patch_pos_embeds.split(plan.hw_splits)
        pos_embeds = torch.cat([
            chunk.repeat(t, 1)
            .view(t, h // merge_size, merge_size, w // merge_size, merge_size, -1)
            .permute(0, 1, 3, 2, 4, 5)
            .flatten(0, 4)
            for chunk, (t, h, w) in zip(chunks, dhp_grid_thw, strict=True)
        ])
    hidden_states = hidden_states + pos_embeds
    rotary_pos_emb = visual.rotary_pos_emb(plan.max_hw)[plan.rot_pos_ids].flatten(1)
    return hidden_states, rotary_pos_emb, plan


def dhp_vision_patch_merger_forward(merger, x: torch.Tensor, spatial_ring, split_sizes) -> torch.Tensor:
    """Gather spatial Ring vision tokens and apply a Qwen-style PatchMerger."""
    if not merger.use_postshuffle_norm:
        x = merger.norm(x)
    x = packed_data_gather_forward_split_backward(x, split_sizes, spatial_ring.group, dim=0)
    x = x.reshape(-1, merger.hidden_size)
    if merger.use_postshuffle_norm:
        x = merger.norm(x)
    return merger.linear_fc2(merger.act_fn(merger.linear_fc1(x)))


def dhp_spatial_video_attention(q, k, v, heads, scale, dropout, context, split_sizes):
    """Run non-causal spatial TND Ring Attention inside a vision tower."""
    from mindspeed_mm.fsdp.ops.flash_attn.flash_attn import do_ring_attention

    return do_ring_attention(
        q, k, v, heads, scale, False, fa_layout="TND", dropout_p=dropout,
        seq_split_lens=split_sizes, dhp_context=context,
    )


def dhp_encode_qwen_vision(
    visual,
    get_video_features: Callable,
    pixels: torch.Tensor,
    grid: torch.Tensor,
    context: DHPContext,
    *,
    transfer=None,
    source_grid=None,
    replicated: bool = False,
    owners=None,
    grid_tuples=None,
    source_grid_tuples=None,
):
    """Shared DHP vision dispatch for Qwen3-VL / Qwen3-VL-MoE vision towers."""
    merge_area = visual.spatial_merge_size ** 2

    def _encode_video(px, g, g_tuples=None):
        main, deep = visual(px.type(visual.dtype), grid_thw=g, dhp_grid_thw=g_tuples)
        sizes = (
            [t * h * w // merge_area for t, h, w in g_tuples]
            if g_tuples is not None
            else (g.prod(-1) // merge_area).tolist()
        )
        return main.split(sizes), deep

    if owners is not None:
        if source_grid_tuples is not None:
            return owners.encode(_encode_video, pixels, source_grid, context, grid_tuples=source_grid_tuples)
        return owners.encode(get_video_features, pixels, source_grid, context)
    if transfer is None:
        if replicated or context.size == 1 or (
            any(h * w < context.size for _, h, w in grid_tuples)
            if grid_tuples is not None
            else (grid[:, 1] * grid[:, 2] < context.size).any().item()
        ):
            main, deep = (
                _encode_video(pixels, grid, grid_tuples)
                if grid_tuples is not None
                else get_video_features(pixels, grid)
            )
            return apply_cp1_leader_vjp(context, main, deep) if context.size > 1 else (main, deep)
        transfer = VisionTransfer.same_group(context)
        source_grid = grid
        source_grid_tuples = grid_tuples

    main, deep = visual(
        pixels.to(visual.dtype),
        grid_thw=source_grid,
        spatial_ring=transfer.source,
        dhp_grid_thw=source_grid_tuples,
    )
    (main,), deep = transfer_vision_levels(transfer, main, deep)
    sizes = (
        [t * h * w // merge_area for t, h, w in grid_tuples]
        if grid_tuples is not None
        else (grid.prod(-1) // merge_area).tolist()
    )
    return main.split(sizes), deep


def build_packed_mrope_positions(
    get_rope_index_fn,
    input_ids,
    attention_mask,
    video_grid_thw=None,
    segments=None,
    *,
    image_grid_thw=None,
):
    """Run native mRoPE construction independently at each packed sample boundary."""
    ids_by_sample = input_ids.split(segments, dim=1)
    masks = attention_mask.split(segments, dim=1) if attention_mask is not None else [None] * len(segments)
    vid_grids = video_grid_thw.split(1) if video_grid_thw is not None else [None] * len(segments)
    img_grids = image_grid_thw.split(1) if image_grid_thw is not None else [None] * len(segments)
    return torch.cat(
        [
            get_rope_index_fn(ids, image_grid_thw=img_g, video_grid_thw=vid_g, attention_mask=mask)[0]
            for ids, img_g, vid_g, mask in zip(ids_by_sample, img_grids, vid_grids, masks, strict=True)
        ],
        dim=-1,
    )


def validate_dhp_vlm_forward_args(
    model,
    dhp_context: DHPContext,
    *,
    pixel_values=None,
    image_grid_thw=None,
    pixel_values_videos=None,
    video_grid_thw=None,
    labels=None,
    model_name: str = "DHP",
) -> None:
    """Validate common DHP VLM forward invariants."""
    if pixel_values is not None or image_grid_thw is not None:
        raise ValueError(f"{model_name} DHP currently supports text and video batches only.")
    if (pixel_values_videos is None) != (video_grid_thw is None):
        raise ValueError(f"{model_name} DHP requires both video patch values and their grid.")
    if getattr(model, "enable_chunk_loss", False):
        raise ValueError(f"{model_name} DHP requires chunk loss to be disabled.")
    if labels is not None:
        raise ValueError(f"{model_name} DHP labels must be handled by the training step.")


def select_dhp_visual_rows(visual_mask: torch.Tensor, token_indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Match local zigzag sequence positions to rows of the full video's merged features."""
    full_mask = visual_mask[0]
    local_positions = full_mask.index_select(0, token_indices).nonzero(as_tuple=True)[0]
    full_positions = token_indices.index_select(0, local_positions)
    feature_rows = full_mask.cumsum(0, dtype=torch.long).index_select(0, full_positions) - 1
    return local_positions, feature_rows


def validate_dhp_right_padding(attention_mask: torch.Tensor, expected_shape, segments=None, model_name: str = "DHP"):
    """Validate a 2D binary right-padding mask, allowing segment resets between packed rows."""
    if attention_mask.shape != expected_shape:
        raise ValueError(f"{model_name} DHP requires a two-dimensional right-padding mask.")
    valid = attention_mask.bool()
    non_binary = ((attention_mask != 0) & (attention_mask != 1)).any()
    invalid_padding = valid[:, 1:] & ~valid[:, :-1]
    if segments is not None:
        offset = 0
        for size in segments[:-1]:
            offset += size
            invalid_padding[:, offset - 1] = False
    if non_binary | invalid_padding.any():
        raise ValueError("DHP expects right padding within each sequence.")


def prepare_dhp_decoder_inputs(
    decoder_module,
    inputs_embeds: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    position_ids: torch.Tensor,
    text_position_ids: torch.Tensor,
    cache_position: torch.Tensor,
    dhp_context: DHPContext,
    *,
    segments=None,
    validated_mask: bool = False,
    visual_pos_masks: Optional[torch.Tensor] = None,
    deepstack_visual_embeds: Optional[list[torch.Tensor]] = None,
    precomputed_visual_positions: Optional[torch.Tensor] = None,
    use_cache: Optional[bool] = None,
    past_key_values=None,
    use_packing: bool = False,
    model_name: str = "DHP",
) -> DHPDecoderState:
    """Validate and zigzag-partition decoder inputs for one DHP Ring group."""
    if not decoder_module.training or use_cache or past_key_values is not None:
        raise ValueError(f"{model_name} DHP supports training without a KV cache only.")
    if use_packing:
        raise ValueError("Use dhp_segment_lengths for DHP packing instead of native cu_seqlens.")
    if inputs_embeds.shape[0] != 1:
        raise ValueError(f"{model_name} DHP requires a single flattened token row per group.")
    if decoder_module.config._attn_implementation not in ("flash_attention_2", "flash_attention_3"):
        raise ValueError(f"{model_name} DHP requires the native FlashAttention implementation.")
    if attention_mask is not None and not validated_mask:
        validate_dhp_right_padding(attention_mask, inputs_embeds.shape[:2], segments=segments, model_name=model_name)

    local_visual_positions = None
    local_indices = None
    if dhp_context.size > 1:
        group_lengths = segments if segments is not None else (inputs_embeds.shape[1],)
        local_indices = packed_zigzag_indices(group_lengths, dhp_context, inputs_embeds.device)
        inputs_embeds = inputs_embeds.index_select(1, local_indices)
        pos_dim = 2 if position_ids.ndim == 3 else 1
        position_ids = position_ids.index_select(pos_dim, local_indices)
        text_position_ids = text_position_ids.index_select(1, local_indices)
        cache_position = cache_position.index_select(0, local_indices)
        if deepstack_visual_embeds is not None:
            local_visual_positions, visual_rows = select_dhp_visual_rows(visual_pos_masks, local_indices)
            deepstack_visual_embeds = [
                feature.index_select(0, visual_rows) for feature in deepstack_visual_embeds
            ]
    elif deepstack_visual_embeds is not None:
        local_visual_positions = precomputed_visual_positions
        if local_visual_positions is None:
            local_visual_positions = visual_pos_masks[0].nonzero(as_tuple=True)[0]

    return DHPDecoderState(
        inputs_embeds=inputs_embeds,
        position_ids=position_ids,
        text_position_ids=text_position_ids,
        cache_position=cache_position,
        deepstack_visual_embeds=deepstack_visual_embeds,
        local_visual_positions=local_visual_positions,
        local_indices=local_indices,
    )


def apply_dhp_deepstack(
    hidden_states: torch.Tensor,
    local_visual_positions: torch.Tensor,
    deepstack_feature: torch.Tensor,
) -> torch.Tensor:
    """Add local DeepStack visual features while keeping autograd edges for zero-visual ranks."""
    features = deepstack_feature.to(hidden_states)
    return hidden_states.index_add(1, local_visual_positions, features.unsqueeze(0))


def dhp_attention_total_seq_len(
    hidden_states: torch.Tensor,
    dhp_context: Optional[DHPContext],
    kwargs: dict,
    get_total_seq_len: Callable[[], Optional[int]],
):
    """Return total sequence length for attention and configure BNSD layout under DHP."""
    if dhp_context is None:
        return get_total_seq_len()
    kwargs["input_layout"] = "BNSD"
    return hidden_states.shape[1] * dhp_context.size


def model_accepts_dhp_context(model) -> bool:
    """Check whether ``model.forward`` declares an explicit ``dhp_context`` parameter."""
    unwrapped = getattr(model, "module", model)
    cls = type(unwrapped)
    cached = _SUPPORTS_DHP_CONTEXT_CACHE.get(cls)
    if cached is not None:
        return cached
    try:
        params = inspect.signature(unwrapped.forward).parameters
        supported = "dhp_context" in params
    except (TypeError, ValueError):
        supported = False
    _SUPPORTS_DHP_CONTEXT_CACHE[cls] = supported
    return supported


def _is_standard_hf_image_vlm(unwrapped, call_kwargs: dict) -> bool:
    base = getattr(unwrapped, "model", None)
    return (
        "pixel_values" in call_kwargs
        and call_kwargs["pixel_values"] is not None
        and base is not None
        and hasattr(base, "get_image_features")
        and hasattr(base, "get_placeholder_mask")
        and hasattr(base, "language_model")
        and hasattr(unwrapped, "lm_head")
    )


def _validate_hf_flash_attn(module, model_name: str) -> None:
    cfg = getattr(module, "config", None)
    if cfg is None or not hasattr(cfg, "_attn_implementation"):
        return
    impl = getattr(cfg, "_attn_implementation", None)
    if impl not in ("flash_attention_2", "flash_attention_3"):
        raise ValueError(
            f"{model_name} DHP requires flash_attention_2/flash_attention_3 on the language decoder "
            f"(got {impl!r})."
        )


def _call_standard_hf_image_vlm(model, unwrapped, call_kwargs: dict, dhp_context: DHPContext):
    """Run an unmodified HF image VLM (e.g. LlavaForConditionalGeneration) under FSDP2 DHP.

    Always enters through the root ``model(...)`` so FSDP2 lazy initialization,
    resharding, and gradient-sync hooks execute in native root-first order.
    """
    _validate_hf_flash_attn(unwrapped.model.language_model, "HF-VLM")
    input_ids = call_kwargs["input_ids"]
    segments = call_kwargs.pop("dhp_segment_lengths", None)
    validated_mask = call_kwargs.pop("dhp_validated_attention_mask", False)
    attention_mask = call_kwargs.pop("attention_mask", None)
    owners = call_kwargs.pop("dhp_vision_owners", None)
    call_kwargs.pop("dhp_replicated_vision", None)
    call_kwargs.pop("dhp_vision_transfer", None)
    call_kwargs.pop("dhp_source_grid_thw", None)
    call_kwargs.pop("dhp_visual_positions", None)
    call_kwargs.pop("dhp_video_grid_tuples", None)
    call_kwargs.pop("dhp_source_grid_tuples", None)

    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("Generic HF VLM DHP requires a single flattened token row [1, seq_len]")
    if attention_mask is not None and not validated_mask:
        validate_dhp_right_padding(attention_mask, input_ids.shape, segments=segments, model_name="HF-VLM")

    position_ids = call_kwargs.pop("position_ids", None)
    if position_ids is None:
        if segments is not None:
            position_ids = torch.cat(
                [torch.arange(size, device=input_ids.device, dtype=input_ids.dtype) for size in segments]
            ).unsqueeze(0)
        else:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device, dtype=input_ids.dtype).unsqueeze(0)

    base = unwrapped.model
    orig_get_image_features = base.get_image_features

    def _dhp_get_image_features(pixel_values, **img_kwargs):
        def _encode_one(px, _grid=None):
            feats = orig_get_image_features(pixel_values=px, **img_kwargs)
            if isinstance(feats, (list, tuple)):
                return torch.cat(feats, dim=0)
            return feats.reshape(-1, feats.shape[-1])

        if owners is not None:
            return owners.encode(_encode_one, pixel_values, None, dhp_context)
        feats = orig_get_image_features(pixel_values=pixel_values, **img_kwargs)
        if dhp_context.size > 1:
            if isinstance(feats, (list, tuple)):
                reduced, _ = apply_cp1_leader_vjp(dhp_context, tuple(feats), [])
                return list(reduced)
            (reduced,), _ = apply_cp1_leader_vjp(dhp_context, (feats,), [])
            return reduced
        return feats

    def _decoder_pre_hook(_mod, args, kwargs):
        kw = dict(kwargs)
        embeds = kw.get("inputs_embeds")
        pos = kw.get("position_ids")
        if pos is None:
            pos = position_ids
        if embeds is not None and dhp_context.size > 1:
            group_lengths = segments if segments is not None else (embeds.shape[1],)
            indices = packed_zigzag_indices(group_lengths, dhp_context, embeds.device)
            kw["inputs_embeds"] = embeds.index_select(1, indices)
            pos_dim = 2 if pos.ndim == 3 else 1
            kw["position_ids"] = pos.index_select(pos_dim, indices)
        else:
            kw["position_ids"] = pos
        kw["attention_mask"] = None
        kw["dhp_context"] = dhp_context
        kw["dhp_auto_bnsd"] = True
        if segments is not None:
            kw["dhp_segment_lengths"] = segments
        return args, kw

    handle = base.language_model.register_forward_pre_hook(_decoder_pre_hook, with_kwargs=True)
    base.get_image_features = _dhp_get_image_features
    try:
        return model(
            attention_mask=None,
            position_ids=position_ids,
            use_cache=False,
            **call_kwargs,
        )
    finally:
        base.get_image_features = orig_get_image_features
        handle.remove()


def call_dhp_model(model, inputs: dict, dhp_context: DHPContext):
    """Invoke either a native DHP-aware model or a standard HuggingFace CausalLM / image VLM."""
    if model_accepts_dhp_context(model):
        return model(**inputs, dhp_context=dhp_context, use_cache=False)

    unwrapped = getattr(model, "module", model)
    if getattr(unwrapped, "enable_chunk_loss", False):
        raise ValueError("Generic CausalLM/VLM DHP requires chunk loss to be disabled.")
    call_kwargs = dict(inputs)
    if _is_standard_hf_image_vlm(unwrapped, call_kwargs):
        return _call_standard_hf_image_vlm(model, unwrapped, call_kwargs, dhp_context)

    _validate_hf_flash_attn(unwrapped, "CausalLM")
    input_ids = call_kwargs["input_ids"]
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("Generic CausalLM DHP requires a single flattened token row [1, seq_len]")

    segments = call_kwargs.get("dhp_segment_lengths")
    validated_mask = call_kwargs.pop("dhp_validated_attention_mask", False)
    attention_mask = call_kwargs.pop("attention_mask", None)
    if attention_mask is not None and not validated_mask:
        validate_dhp_right_padding(attention_mask, input_ids.shape, segments=segments, model_name="CausalLM")

    position_ids = call_kwargs.get("position_ids")
    if position_ids is None:
        if segments is not None:
            position_ids = torch.cat(
                [torch.arange(size, device=input_ids.device, dtype=input_ids.dtype) for size in segments]
            ).unsqueeze(0)
        else:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device, dtype=input_ids.dtype).unsqueeze(0)

    if dhp_context.size > 1:
        group_lengths = segments if segments is not None else (input_ids.shape[1],)
        indices = packed_zigzag_indices(group_lengths, dhp_context, input_ids.device)
        input_ids = input_ids.index_select(1, indices)
        pos_dim = 2 if position_ids.ndim == 3 else 1
        position_ids = position_ids.index_select(pos_dim, indices)

    call_kwargs["input_ids"] = input_ids
    call_kwargs["position_ids"] = position_ids
    # Causality masks right-padding tokens; passing attention_mask=None avoids
    # dense 4D mask materialization and satisfies FlashAttention DHP invariants.
    call_kwargs["attention_mask"] = None
    call_kwargs["dhp_context"] = dhp_context
    call_kwargs["dhp_auto_bnsd"] = True
    call_kwargs["use_cache"] = False
    return model(**call_kwargs)
