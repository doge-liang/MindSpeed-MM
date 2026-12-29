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

"""Text and video-caption routing on a fixed FSDP2 mesh."""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.distributed as dist

from mindspeed_mm.fsdp.distributed.context_parallel.dhp_cost import DHPTimeEstimator, qwen_video_mask_factor
from mindspeed_mm.fsdp.distributed.context_parallel.dhp_planner import aligned_ring_length, plan_dhp_batch, plan_dhp_step
from mindspeed_mm.fsdp.distributed.context_parallel.dhp_runtime import DHPContext, DHPGroupRegistry, packed_zigzag_indices
from mindspeed_mm.fsdp.distributed.context_parallel.dhp_vision_shards import ShardedVisionOwners
from mindspeed_mm.fsdp.distributed.context_parallel.fixed_vision import VisionTransfer

IGNORE_LABEL = -100
# Require multi-CP layouts to beat balanced zero-comm <1xN> by at least 20% in the
# per-group LLM cost model before incurring Ring P2P, FSDP cross-group sync, and
# multi-round ShardedVisionOwners overhead.
_REAL_CP1_ADVANTAGE_RATIO = 1.2


@dataclass(frozen=True)
class DHPTextBatch:
    input_ids: torch.Tensor
    local_labels: torch.Tensor
    context: DHPContext
    valid_tokens: int
    layout: tuple[int, ...]
    pixel_values_videos: torch.Tensor | None = None
    video_grid_thw: torch.Tensor | None = None
    attention_mask: torch.Tensor | None = None
    # video_grid_thw belongs to the text sample; pixels and source_grid belong to its vision producer.
    source_grid: torch.Tensor | None = None
    vision_transfer: VisionTransfer | None = None
    replicated_vision: bool = False
    # Full padded lengths for independently causal samples in the same Ring group.
    segment_lengths: tuple[int, ...] | None = None
    sample_indices: tuple[int, ...] = ()
    vision_owners: ShardedVisionOwners | None = None
    position_ids: torch.Tensor | None = None
    visual_positions: torch.Tensor | None = None
    video_grid_tuples: tuple[tuple[int, int, int], ...] | None = None
    source_grid_tuples: tuple[tuple[int, int, int], ...] | None = None


@dataclass(frozen=True)
class _DHPSourceBatch:
    batch: dict
    lengths: tuple[int, ...]
    mask: torch.Tensor
    video_offsets: tuple[int, ...]
    vision_cp: int | None
    video_samples: tuple[_CachedVideoSample, ...]


@dataclass(frozen=True)
class _CachedVideoSample:
    grid: tuple[int, int, int]
    mask_factor: float
    visual_positions_1d: torch.Tensor
    rope_3xL: torch.Tensor


def compute_qwen3vl_video_rope_index(
    input_ids_1d: torch.Tensor,
    length: int,
    grid_thw: tuple[int, int, int] | None,
    model_config,
    *,
    padded_length: int | None = None,
    video_starts: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Build CPU mRoPE positions for a right-padded text or validated video sample."""
    dtype = input_ids_1d.dtype
    positions = torch.ones((3, length if padded_length is None else padded_length), dtype=dtype)
    if grid_thw is None:
        positions[:, :length] = torch.arange(length, dtype=dtype)
        return positions

    t, h, w = grid_thw
    merge = model_config.vision_config.spatial_merge_size
    llm_h, llm_w = h // merge, w // merge
    frame_tokens = llm_h * llm_w
    if video_starts is None:
        video_positions = (input_ids_1d[:length] == model_config.video_token_id).nonzero().flatten()
        frame_starts = video_positions[::frame_tokens].tolist()
    else:
        frame_starts = [start + 1 for start in video_starts]
    if len(frame_starts) != t:
        raise ValueError("DHP video placeholders do not match the sample's video grid")

    h_index = torch.arange(llm_h, dtype=dtype)[:, None].expand(llm_h, llm_w).flatten()
    w_index = torch.arange(llm_w, dtype=dtype)[None, :].expand(llm_h, llm_w).flatten()
    frame_base = torch.stack((torch.zeros(frame_tokens, dtype=dtype), h_index, w_index))
    frame_extent = max(llm_h, llm_w)
    st = st_idx = 0
    for ed in frame_starts:
        text_len = ed - st
        if text_len > 0:
            positions[:, st:ed] = torch.arange(text_len, dtype=dtype) + st_idx
        positions[:, ed:ed + frame_tokens] = frame_base + (text_len + st_idx)
        st_idx += text_len + frame_extent
        st = ed + frame_tokens
    if st < length:
        positions[:, st:length] = torch.arange(length - st, dtype=dtype) + st_idx
    return positions


def logical_batch_size(config) -> int:
    if type(config.tokens_per_rank) is not int or config.tokens_per_rank < 2 or config.tokens_per_rank % 2:
        raise ValueError("DHP tokens_per_rank must be a positive even integer")
    if getattr(config, "layouts", None):
        raise ValueError("Remove features.dhp.layouts and set features.dhp.samples_per_step instead")
    sample_count = config.samples_per_step
    if type(sample_count) is not int or sample_count < 1:
        raise ValueError("Set features.dhp.samples_per_step to a positive integer")
    return sample_count


class DHPTextRouter:
    """Route a replicated logical pool to disjoint language groups on the fixed mesh."""

    def __init__(self, config, model_config=None, *, vision_trainable=None):
        self.sample_count = logical_batch_size(config)
        self.sequence_packing = getattr(config, "sequence_packing", False)
        self.dynamic_microbatches = bool(getattr(config, "dynamic_microbatches", False))
        self.sparse_lm_head = bool(getattr(config, "sparse_lm_head", False))
        self.weight_residency = getattr(config, "weight_residency", "none")
        if self.weight_residency not in ("none", "vision", "all"):
            raise ValueError("DHP weight_residency must be none, vision, or all")
        self.packed_vision_owners = getattr(config, "packed_vision_owners", False)
        self.cache_rope_index = bool(getattr(config, "cache_rope_index", True))
        self.model_config = model_config
        self.vision_trainable = vision_trainable
        self.cost_profile_path = getattr(config, "cost_profile_path", None)
        self.time_estimator = None
        self._profile_digest = b""
        self.fixed_vision_cp = getattr(config, "fixed_vision_cp", None)
        self.tokens_per_rank = config.tokens_per_rank
        self.warmup_steps = config.warmup_steps
        if type(self.warmup_steps) is not int or self.warmup_steps < 0:
            raise ValueError("DHP warmup_steps must be a nonnegative integer")
        self._prepared_steps = 0
        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()
        if self.dynamic_microbatches and not self.sequence_packing:
            raise ValueError("DHP dynamic_microbatches requires sequence_packing=True")
        if self.dynamic_microbatches and self.fixed_vision_cp not in (None, 1):
            raise ValueError("DHP dynamic_microbatches requires fixed_vision_cp=None or 1")
        if not self.sequence_packing and self.sample_count > self.world_size:
            raise ValueError("DHP samples_per_step cannot exceed the number of ranks in single-sequence mode")
        if self.fixed_vision_cp is not None and (
            type(self.fixed_vision_cp) is not int or
            (self.fixed_vision_cp != 1 and self.fixed_vision_cp * self.sample_count != self.world_size)
        ):
            raise ValueError("fixed_vision_cp must be 1 or use exactly one fixed vision group per input row")
        self.groups = DHPGroupRegistry()

    def _load_cost_profile(self):
        if not self.cost_profile_path:
            raise ValueError("Set features.dhp.cost_profile_path to the fitted DHP time profile JSON")
        path = Path(self.cost_profile_path)
        try:
            profile = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read DHP cost profile {path}: {exc}") from exc
        self.time_estimator = DHPTimeEstimator.from_profile(profile)
        self._profile_digest = hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).digest()

    def _video_offsets(self, batch, lengths):
        """Map each logical row to one video's patches, before sorting by sequence length."""
        pixels = batch.get("pixel_values_videos")
        loader = batch.get("video_pixel_loader")
        grid = batch.get("video_grid_thw")
        cfg = self.model_config
        if pixels is not None and loader is not None:
            raise ValueError("Supply either pixel_values_videos or video_pixel_loader, not both")
        if loader is not None and not callable(loader):
            raise ValueError("DHP video_pixel_loader must be callable")
        if pixels is None and loader is None and grid is None:
            if cfg is not None and hasattr(cfg, "video_token_id"):
                for row, length in zip(batch["input_ids"], lengths):
                    ids = row[:length]
                    if ((ids == cfg.video_token_id) | (ids == cfg.image_token_id)).any().item():
                        raise ValueError("DHP visual placeholders require a matching video payload")
            return (), None, ()
        if (pixels is None and loader is None) or grid is None or cfg is None:
            raise ValueError("DHP video routing requires pixel_values_videos (or video_pixel_loader), video_grid_thw and the model config")
        if grid.dtype not in (torch.int32, torch.int64) or grid.shape != (len(lengths), 3):
            raise ValueError("DHP video batches require one integer video_grid_thw row per input sample")
        vision = cfg.vision_config
        patch_dim = vision.in_channels * vision.temporal_patch_size * vision.patch_size ** 2
        if pixels is not None and (pixels.ndim != 2 or pixels.shape[1] != patch_dim or not pixels.is_floating_point()):
            raise ValueError(f"DHP video patches must have floating shape [total_patches, {patch_dim}]")
        vision_cp = self.fixed_vision_cp
        if vision_cp is None:
            if self.dynamic_microbatches:
                vision_cp = 1
            else:
                vision_cp = self.world_size // len(lengths) if self.world_size % len(lengths) == 0 else 1
        offsets = [0]
        merge = vision.spatial_merge_size
        video_samples = []
        for row, length, grid_values in zip(batch["input_ids"], lengths, grid.tolist(), strict=True):
            grid_tuple = tuple(grid_values)
            t, h, w = grid_tuple
            if min(t, h, w) <= 0 or h % merge or w % merge:
                raise ValueError("Invalid DHP video_grid_thw for the model's spatial merge size")
            if h * w < vision_cp:
                if self.fixed_vision_cp is not None:
                    raise ValueError(f"Video segment has {h * w} spatial patches for fixed_vision_cp={vision_cp}; "
                                     "spatial Ring TND needs a nonempty segment on every rank. Use CP1 or auto.")
                # Every rank sees the whole pool before group creation. Choose one
                # uniform fallback for this microbatch, keeping the FSDP call order.
                vision_cp = 1
            ids = row[:length]
            starts = (ids == cfg.vision_start_token_id).nonzero().flatten()
            ends = (ids == cfg.vision_end_token_id).nonzero().flatten()
            positions = (ids == cfg.video_token_id).nonzero().flatten()
            frame_tokens = (h // merge) * (w // merge)
            # Qwen3-VL gives each temporal grid slice its own start/end pair,
            # with text timestamps between slices of the same video.
            if (starts.numel() != t or positions.numel() != t * frame_tokens
                    or not torch.equal(ends, starts + frame_tokens + 1)
                    or (ids == cfg.image_token_id).any().item()):
                raise ValueError("DHP video placeholders do not match the sample's video grid")
            frame_positions = starts[:, None] + torch.arange(1, frame_tokens + 1, device=ids.device)
            if not torch.equal(positions, frame_positions.flatten()):
                raise ValueError("DHP video placeholders must be contiguous within each temporal grid slice")
            patch_count = t * h * w
            offsets.append(offsets[-1] + patch_count)
            if self.cache_rope_index:
                rope = compute_qwen3vl_video_rope_index(ids, length, grid_tuple, cfg,
                                                       video_starts=tuple(starts.tolist()))
                video_samples.append(_CachedVideoSample(grid_tuple, qwen_video_mask_factor(length, grid_tuple),
                                                       positions, rope))
        if pixels is not None and offsets[-1] != pixels.shape[0]:
            raise ValueError("DHP video patch count does not match video_grid_thw")
        return tuple(offsets), vision_cp, tuple(video_samples)

    def _validate_batch(self, batch: dict, expected_samples: int | None = None) -> _DHPSourceBatch:
        expected = self.sample_count if expected_samples is None else expected_samples
        required = {"input_ids", "labels", "sample_ids"}
        allowed_optional = {
            "attention_mask", "pixel_values_videos", "video_grid_thw",
            "video_pixel_loader", "video_pixel_digests",
        }
        unsupported = set(batch) - required - allowed_optional
        if unsupported or not required.issubset(batch):
            raise ValueError(f"DHP batch requires {sorted(required)}; unexpected={sorted(unsupported)}")
        input_ids, labels, sample_ids = batch["input_ids"], batch["labels"], batch["sample_ids"]
        if input_ids.ndim != 2 or input_ids.shape != labels.shape or input_ids.shape[0] != expected:
            raise ValueError("DHP expects matching [logical_batch_size, sequence] input_ids and labels")
        if input_ids.dtype != torch.long or labels.dtype != torch.long:
            raise ValueError("DHP input_ids and labels must be torch.long tensors")
        if sample_ids.dtype not in (torch.int32, torch.int64) or sample_ids.shape != (expected,):
            raise ValueError("DHP requires one stable integer sample_id per input row")
        if len(set(sample_ids.cpu().tolist())) != expected:
            raise ValueError("DHP sample_ids must be unique within the logical microbatch")
        digests = batch.get("video_pixel_digests")
        if digests is not None and len(digests) != expected:
            raise ValueError("DHP video_pixel_digests must match logical batch size")

        mask = batch.get("attention_mask")
        if mask is None:
            mask = torch.ones_like(input_ids, dtype=torch.bool)
        if mask.shape != input_ids.shape or not ((mask == 0) | (mask == 1)).all().item():
            raise ValueError("DHP attention_mask must match input_ids and contain only 0 or 1")
        mask = mask.bool()
        if (mask[:, 1:] & ~mask[:, :-1]).any().item():
            raise ValueError("DHP requires right padding")
        lengths = tuple(mask.sum(dim=1).cpu().tolist())
        if min(lengths) < 1:
            raise ValueError("DHP input rows must each have at least one real token")
        video_offsets, vision_cp, video_samples = self._video_offsets(batch, lengths)
        return _DHPSourceBatch(batch, lengths, mask, video_offsets, vision_cp, video_samples)

    def _batch_fingerprint(self, source: _DHPSourceBatch, plans: tuple) -> bytes:
        batch = source.batch
        fingerprint = hashlib.sha256(self._profile_digest)
        fingerprint.update(repr((self.fixed_vision_cp, self.sequence_packing, self.dynamic_microbatches,
                                 self.packed_vision_owners, self.cache_rope_index,
                                 self.sparse_lm_head, self.weight_residency)).encode())
        fingerprint.update(repr(tuple(
            tuple((group.sample_indices, group.cp_size) for group in plan.groups) for plan in plans
        )).encode())
        tensors = [batch["sample_ids"], batch["input_ids"], batch["labels"], source.mask]
        if source.video_offsets:
            tensors.append(batch["video_grid_thw"])
            if batch.get("pixel_values_videos") is not None:
                tensors.append(batch["pixel_values_videos"])
        for tensor in tensors:
            fingerprint.update(str((tensor.dtype, tuple(tensor.shape))).encode())
            # Hash the host buffer directly, including bf16 storage, without a second pixel-sized bytes allocation.
            fingerprint.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy())
        digests = batch.get("video_pixel_digests")
        if digests is not None:
            fingerprint.update(repr(tuple(digests)).encode())
        return fingerprint.digest()

    def _prepare_source(self, batch: dict, expected_samples: int | None = None):
        # Route video pools on the host. Only stage this rank's patches for the current forward.
        if batch.get("pixel_values_videos") is not None or batch.get("video_pixel_loader") is not None:
            batch = {key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                     for key, value in batch.items()}
        source = self._validate_batch(batch, expected_samples=expected_samples)
        if self.time_estimator is None:
            self._load_cost_profile()
        self.time_estimator.check_scope(self.world_size, source.vision_cp, self.vision_trainable)
        lengths = source.lengths
        mask_factors = None
        if source.video_samples:
            mask_factors = tuple(sample.mask_factor for sample in source.video_samples)
        elif source.video_offsets:
            mask_factors = tuple(
                qwen_video_mask_factor(length, grid)
                for length, grid in zip(lengths, batch["video_grid_thw"].tolist(), strict=True)
            )
        return source, mask_factors

    def _cp1_advantage_ratio(self) -> float:
        if self.sequence_packing and self.time_estimator is not None and self.time_estimator.has_ring_communication:
            return _REAL_CP1_ADVANTAGE_RATIO
        return 1.0

    def _prepare(self, batch: dict):
        source, mask_factors = self._prepare_source(batch)
        plan = plan_dhp_batch(
            source.lengths,
            total_ranks=self.world_size,
            tokens_per_rank=self.tokens_per_rank,
            one_sample_per_group=not self.sequence_packing,
            packed_ring=self.sequence_packing,
            time_estimator=self.time_estimator,
            mask_factors=mask_factors,
            cp1_advantage_ratio=self._cp1_advantage_ratio(),
        )
        shifted = source.batch["labels"][:, 1:].masked_fill(~source.mask[:, 1:], IGNORE_LABEL)
        valid_tokens = int((shifted != IGNORE_LABEL).sum().item())
        return self._route_host(plan, source, shifted, valid_tokens), self._batch_fingerprint(source, (plan,))

    def _merge_raw_batches(self, raw_batches: list[dict]) -> dict:
        if len(raw_batches) == 1:
            return raw_batches[0]
        max_len = max(b["input_ids"].shape[1] for b in raw_batches)
        ids_list, labels_list, masks_list, sample_ids_list = [], [], [], []
        for b in raw_batches:
            rows, width = b["input_ids"].shape
            pad = max_len - width
            m = b.get("attention_mask")
            if m is None:
                m = torch.ones_like(b["input_ids"])
            if pad > 0:
                ids_list.append(torch.nn.functional.pad(b["input_ids"], (0, pad), value=0))
                labels_list.append(torch.nn.functional.pad(b["labels"], (0, pad), value=IGNORE_LABEL))
                masks_list.append(torch.nn.functional.pad(m, (0, pad), value=0))
            else:
                ids_list.append(b["input_ids"])
                labels_list.append(b["labels"])
                masks_list.append(m)
            sample_ids_list.append(b["sample_ids"])
        merged = {
            "input_ids": torch.cat(ids_list, dim=0),
            "labels": torch.cat(labels_list, dim=0),
            "attention_mask": torch.cat(masks_list, dim=0),
            "sample_ids": torch.cat(sample_ids_list, dim=0),
        }
        has_grid = [b.get("video_grid_thw") is not None for b in raw_batches]
        if any(has_grid):
            if not all(has_grid):
                raise ValueError("Cannot mix video and text-only chunks within one dynamic DHP step")
            merged["video_grid_thw"] = torch.cat([b["video_grid_thw"] for b in raw_batches], dim=0)
        has_pixels = [b.get("pixel_values_videos") is not None for b in raw_batches]
        has_loader = [b.get("video_pixel_loader") is not None for b in raw_batches]
        if any(has_pixels):
            if not all(has_pixels) or any(has_loader):
                raise ValueError("All chunks in a dynamic DHP step must use the same video payload mode")
            merged["pixel_values_videos"] = torch.cat([b["pixel_values_videos"] for b in raw_batches], dim=0)
        elif any(has_loader):
            if not all(has_loader):
                raise ValueError("All chunks in a dynamic DHP step must supply video_pixel_loader")
            chunk_sizes = [b["input_ids"].shape[0] for b in raw_batches]
            chunk_starts = tuple(itertools.accumulate(chunk_sizes, initial=0))
            loaders = tuple(b["video_pixel_loader"] for b in raw_batches)

            def merged_loader(indices: tuple[int, ...]) -> torch.Tensor:
                parts = []
                for idx in indices:
                    c = next(i for i, stop in enumerate(chunk_starts[1:]) if idx < stop)
                    parts.append(loaders[c]((idx - chunk_starts[c],)))
                return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

            merged["video_pixel_loader"] = merged_loader
        has_digests = [b.get("video_pixel_digests") is not None for b in raw_batches]
        if any(has_digests):
            if not all(has_digests):
                raise ValueError("All chunks in a dynamic DHP step must match on video_pixel_digests")
            merged["video_pixel_digests"] = tuple(d for b in raw_batches for d in b["video_pixel_digests"])
        return merged

    def _prepare_dynamic(self, raw_batches: list[dict], expected_samples: int):
        full_batch = self._merge_raw_batches(raw_batches)
        source, mask_factors = self._prepare_source(full_batch, expected_samples=expected_samples)
        plans = plan_dhp_step(
            source.lengths,
            total_ranks=self.world_size,
            tokens_per_rank=self.tokens_per_rank,
            packed_ring=True,
            time_estimator=self.time_estimator,
            mask_factors=mask_factors,
            cp1_advantage_ratio=self._cp1_advantage_ratio(),
        )
        shifted = source.batch["labels"][:, 1:].masked_fill(~source.mask[:, 1:], IGNORE_LABEL)
        batches = []
        for plan in plans:
            mb_samples = [i for group in plan.groups for i in group.sample_indices]
            mb_valid = int((shifted[mb_samples] != IGNORE_LABEL).sum().item())
            batches.append(self._route_host(plan, source, shifted, mb_valid))
        return batches, self._batch_fingerprint(source, plans)

    def _route_host(self, plan, source, shifted, valid_tokens) -> DHPTextBatch:
        batch = source.batch
        lengths, video_offsets, vision_cp = source.lengths, source.video_offsets, source.vision_cp
        input_ids = batch["input_ids"]
        layout = tuple(group.cp_size for group in plan.groups)
        starts = tuple(itertools.accumulate(layout, initial=0))
        position = next(i for i, stop in enumerate(starts[1:]) if self.rank < stop)
        ranks = tuple(range(starts[position], starts[position + 1]))
        context = DHPContext(None, ranks, self.rank - ranks[0])
        samples = plan.groups[position].sample_indices
        padded = tuple(aligned_ring_length(lengths[i], context.size) for i in samples)
        local_input = input_ids.new_zeros((1, sum(padded)))
        targets = torch.full_like(local_input, IGNORE_LABEL)
        mask = torch.zeros_like(local_input, dtype=torch.bool) if video_offsets or len(samples) > 1 else None
        offset = 0
        for sample, aligned in zip(samples, padded, strict=True):
            size = lengths[sample]
            local_input[0, offset:offset + size] = input_ids[sample, :size]
            # Shift inside the source row; the segment's last position never predicts its neighbour.
            targets[0, offset:offset + size - 1] = shifted[sample, :size - 1]
            if mask is not None:
                mask[0, offset:offset + size] = True
            offset += aligned
        local_labels = targets
        if context.size > 1:
            indices = packed_zigzag_indices(padded, context, device=input_ids.device)
            local_labels = targets.index_select(1, indices)
        rope, visual_positions = self._packed_rope(source, samples, padded, context.size)
        segment_lengths = padded if len(samples) > 1 else None

        if not video_offsets:
            return DHPTextBatch(local_input, local_labels, context, valid_tokens, layout, attention_mask=mask,
                                segment_lengths=segment_lengths, sample_indices=samples, position_ids=rope)
        # Pure CP1 layouts encode all local videos in a single ViT call.
        # Copy only the selected patches to avoid retaining the full pool across microbatches.
        source_samples = samples
        transfer = None
        owners = None
        source_grid = None
        if vision_cp > 1:
            source_sample, source_rank = divmod(self.rank, vision_cp)
            source_start = source_sample * vision_cp
            vision_context = DHPContext(None, tuple(range(source_start, source_start + vision_cp)), source_rank)
            source_samples = (source_sample,)
            merge = self.model_config.vision_config.spatial_merge_size
            rows = [(b - a) // (merge * merge) for a, b in zip(video_offsets, video_offsets[1:])]
            transfer = VisionTransfer.from_plan(vision_context, context, plan.groups, rows, source_sample, samples)
            source_grid = batch["video_grid_thw"][source_sample:source_sample + 1].clone()
        elif (self.packed_vision_owners and self.sequence_packing and vision_cp == 1
              and (self.fixed_vision_cp == 1 or self.dynamic_microbatches)
              and any(size > 1 for size in layout)):
            patch_counts = tuple(b - a for a, b in zip(video_offsets, video_offsets[1:]))
            merge_size = self.model_config.vision_config.spatial_merge_size
            owners = ShardedVisionOwners.from_plan(plan.groups, self.rank, lengths, patch_counts,
                                                   merge_size, input_ids, self.model_config.video_token_id)
            if owners is not None:
                source_samples = owners.source_samples
                source_grid = batch["video_grid_thw"][list(source_samples)]
        loader = batch.get("video_pixel_loader")
        if loader is not None:
            pixels = loader(tuple(source_samples))
            if not isinstance(pixels, torch.Tensor):
                raise ValueError("DHP video_pixel_loader must return a torch.Tensor")
            pixels = pixels.detach().cpu()
            vision = self.model_config.vision_config
            patch_dim = vision.in_channels * vision.temporal_patch_size * vision.patch_size ** 2
            expected_rows = sum(video_offsets[i + 1] - video_offsets[i] for i in source_samples)
            if pixels.ndim != 2 or pixels.shape != (expected_rows, patch_dim) or not pixels.is_floating_point():
                raise ValueError(
                    f"DHP video_pixel_loader returned shape {tuple(pixels.shape)} dtype {pixels.dtype}, "
                    f"expected floating [{expected_rows}, {patch_dim}]"
                )
        else:
            patches = batch["pixel_values_videos"]
            pixels = torch.cat([patches[video_offsets[i]:video_offsets[i + 1]] for i in source_samples])
        grid = batch["video_grid_thw"][list(samples)]
        video_grid_tuples = (tuple(source.video_samples[i].grid for i in samples) if source.video_samples
                             else tuple(map(tuple, grid.tolist())))
        source_grid_tuples = None
        if source_grid is not None:
            source_grid_tuples = (tuple(source.video_samples[i].grid for i in source_samples) if source.video_samples
                                  else tuple(map(tuple, source_grid.tolist())))
        return DHPTextBatch(local_input, local_labels, context, valid_tokens, layout, pixels, grid, mask,
                            source_grid=source_grid, vision_transfer=transfer,
                            replicated_vision=vision_cp == 1 and owners is None, segment_lengths=segment_lengths,
                            sample_indices=samples, vision_owners=owners,
                            position_ids=rope, visual_positions=visual_positions,
                            video_grid_tuples=video_grid_tuples, source_grid_tuples=source_grid_tuples)

    def _packed_rope(self, source, samples, padded, cp_size):
        if not self.cache_rope_index or self.model_config is None:
            return None, None
        ids = source.batch["input_ids"]
        positions = torch.ones((3, 1, sum(padded)), dtype=ids.dtype)
        visual = []
        offset = 0
        for row, width in zip(samples, padded, strict=True):
            length = source.lengths[row]
            if source.video_samples:
                sample = source.video_samples[row]
                rope = sample.rope_3xL
                if cp_size == 1:
                    visual.append(sample.visual_positions_1d + offset if offset else sample.visual_positions_1d)
            else:
                rope = compute_qwen3vl_video_rope_index(ids[row], length, None, self.model_config)
            positions[:, 0, offset:offset + length] = rope
            offset += width
        visual_positions = None
        if visual:
            visual_positions = visual[0] if len(visual) == 1 else torch.cat(visual)
        return positions, visual_positions

    def prepare(self, batch: dict) -> DHPTextBatch:
        """Route one batch as a complete optimizer step."""
        return self.prepare_step(lambda: batch, 1)[0]

    def prepare_step(self, get_batch: Callable[[], dict], accumulation_steps: int) -> list[DHPTextBatch]:
        """Agree on the complete update before creating groups or entering FSDP."""
        allow_create = self._prepared_steps < self.warmup_steps
        digest = hashlib.sha256()
        prepared = []
        local_error = None
        try:
            if type(accumulation_steps) is not int or accumulation_steps < 1:
                raise ValueError("DHP gradient_accumulation_steps must be a positive integer")
            if self.dynamic_microbatches:
                raw_batches = [get_batch() for _ in range(accumulation_steps)]
                prepared, step_digest = self._prepare_dynamic(raw_batches, self.sample_count * accumulation_steps)
                digest.update(step_digest)
            else:
                for _ in range(accumulation_steps):
                    batch, batch_digest = self._prepare(get_batch())
                    prepared.append(batch)
                    digest.update(batch_digest)
            if not any(batch.valid_tokens for batch in prepared):
                raise ValueError("DHP logical batch has no supervised targets across the optimizer step")
        except StopIteration:
            local_error = ValueError("DHP input ended before a complete optimizer step")
        except Exception as exc:
            local_error = exc

        self._agree_batch(digest.digest(), allow_create, (accumulation_steps, len(prepared)), local_error)
        batches = [self._bind_context(batch, allow_create=allow_create) for batch in prepared]
        self._prepared_steps += 1
        return batches

    def _bind_context(self, batch, *, allow_create):
        context = self.groups.for_layout(batch.layout, allow_create=allow_create)
        transfer = batch.vision_transfer
        if transfer is not None:
            layout = (transfer.source.size,) * self.sample_count
            source = self.groups.for_layout(layout, allow_create=allow_create)
            transfer = replace(transfer, source=source, target=context)
        return replace(batch, context=context, vision_transfer=transfer)

    def _agree_batch(self, digest, allow_create, accumulation_steps, local_error):
        records = [None] * self.world_size
        error_message = str(local_error) if local_error is not None else None
        dist.all_gather_object(records, (digest, allow_create, accumulation_steps, error_message))
        errors = [f"rank {rank}: {error}" for rank, (_, _, _, error) in enumerate(records) if error is not None]
        if errors:
            raise ValueError("Unable to build a DHP batch: " + "; ".join(errors)) from local_error
        if any(digest != other for other, _, _, _ in records):
            raise ValueError("Every rank must receive the same DHP logical batch and plan")
        if any(allow_create != other for _, other, _, _ in records):
            raise ValueError("All ranks must agree whether DHP group warmup is active")
        if any(accumulation_steps != other for _, _, other, _ in records):
            raise ValueError("All ranks must agree on DHP gradient_accumulation_steps")
