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

"""Model-agnostic sequence and multimodal routing on a fixed FSDP2 mesh."""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.distributed as dist

from mindspeed_mm.fsdp.distributed.context_parallel.dhp_adapter import (
    DHPModelAdapter,
    DHPVisionMetadata,
    compute_qwen3vl_video_rope_index,
    resolve_dhp_adapter,
)
from mindspeed_mm.fsdp.distributed.context_parallel.dhp_cost import DHPTimeEstimator
from mindspeed_mm.fsdp.distributed.context_parallel.dhp_planner import aligned_ring_length, plan_dhp_batch, plan_dhp_step
from mindspeed_mm.fsdp.distributed.context_parallel.dhp_runtime import DHPContext, DHPGroupRegistry, packed_zigzag_indices
from mindspeed_mm.fsdp.distributed.context_parallel.dhp_vision_shards import ShardedVisionOwners
from mindspeed_mm.fsdp.distributed.context_parallel.fixed_vision import VisionTransfer

__all__ = [
    "IGNORE_LABEL",
    "DHPTextBatch",
    "DHPTextRouter",
    "compute_qwen3vl_video_rope_index",
    "logical_batch_size",
]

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
    modality_inputs: dict | None = None


@dataclass(frozen=True)
class _DHPSourceBatch:
    batch: dict
    lengths: tuple[int, ...]
    mask: torch.Tensor
    vision: DHPVisionMetadata | None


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

    def __init__(
        self,
        config,
        model_config=None,
        *,
        vision_trainable=None,
        model_id: str | None = None,
        adapter: DHPModelAdapter | None = None,
    ):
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
        self.model_id = model_id
        self.adapter = adapter if adapter is not None else resolve_dhp_adapter(model_id, model_config)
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
            type(self.fixed_vision_cp) is not int
            or (self.fixed_vision_cp != 1 and self.fixed_vision_cp * self.sample_count != self.world_size)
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

    def _validate_batch(self, batch: dict, expected_samples: int | None = None) -> _DHPSourceBatch:
        expected = self.sample_count if expected_samples is None else expected_samples
        required = {"input_ids", "labels", "sample_ids"}
        allowed_optional = {"attention_mask"} | set(self.adapter.extra_batch_keys())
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

        vision_meta = self.adapter.inspect_vision(
            batch,
            lengths,
            self.model_config,
            world_size=self.world_size,
            fixed_vision_cp=self.fixed_vision_cp,
            dynamic_microbatches=self.dynamic_microbatches,
            cache_rope_index=self.cache_rope_index,
        )
        return _DHPSourceBatch(batch, lengths, mask, vision_meta)

    def _batch_fingerprint(self, source: _DHPSourceBatch, plans: tuple) -> bytes:
        batch = source.batch
        fingerprint = hashlib.sha256(self._profile_digest)
        fingerprint.update(repr((
            self.adapter.name, self.fixed_vision_cp, self.sequence_packing, self.dynamic_microbatches,
            self.packed_vision_owners, self.cache_rope_index, self.sparse_lm_head, self.weight_residency,
        )).encode())
        fingerprint.update(repr(tuple(
            tuple((group.sample_indices, group.cp_size) for group in plan.groups) for plan in plans
        )).encode())
        for tensor in (batch["sample_ids"], batch["input_ids"], batch["labels"], source.mask):
            fingerprint.update(str((tensor.dtype, tuple(tensor.shape))).encode())
            # Hash the host buffer directly, including bf16 storage, without a second pixel-sized bytes allocation.
            fingerprint.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy())
        self.adapter.fingerprint_modality(fingerprint, batch, source.vision)
        return fingerprint.digest()

    def _prepare_source(self, batch: dict, expected_samples: int | None = None):
        # Route multimodal pools on the host so each rank only stages its own patches.
        if self.adapter.requires_host_staging(batch):
            batch = {
                key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                for key, value in batch.items()
            }
        source = self._validate_batch(batch, expected_samples=expected_samples)
        if self.time_estimator is None:
            self._load_cost_profile()
        vision_cp = None if source.vision is None else source.vision.vision_cp
        modality = "text" if source.vision is None else source.vision.modality
        self.time_estimator.check_scope(
            self.world_size,
            vision_cp,
            self.vision_trainable,
            model_id=self.model_id,
            input_modality=modality,
        )
        mask_factors = None if source.vision is None else source.vision.mask_factors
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
            _, width = b["input_ids"].shape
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
        return self.adapter.merge_modality_chunks(raw_batches, merged)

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

    def _route_host(self, plan, source: _DHPSourceBatch, shifted, valid_tokens) -> DHPTextBatch:
        batch = source.batch
        lengths = source.lengths
        vision = source.vision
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
        mask = torch.zeros_like(local_input, dtype=torch.bool) if vision is not None or len(samples) > 1 else None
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

        rope, visual_positions = self.adapter.build_packed_position_ids(
            input_ids,
            lengths,
            samples,
            padded,
            context.size,
            vision,
            self.model_config,
            cache_rope_index=self.cache_rope_index,
        )
        segment_lengths = padded if len(samples) > 1 else None

        if vision is None:
            return DHPTextBatch(
                local_input,
                local_labels,
                context,
                valid_tokens,
                layout,
                attention_mask=mask,
                segment_lengths=segment_lengths,
                sample_indices=samples,
                position_ids=rope,
            )

        vision_cp = vision.vision_cp
        source_samples = samples
        transfer = None
        owners = None
        if vision_cp > 1:
            source_sample, source_rank = divmod(self.rank, vision_cp)
            source_start = source_sample * vision_cp
            vision_context = DHPContext(None, tuple(range(source_start, source_start + vision_cp)), source_rank)
            source_samples = (source_sample,)
            transfer = VisionTransfer.from_plan(
                vision_context,
                context,
                plan.groups,
                list(vision.merged_token_counts),
                source_sample,
                samples,
            )
        elif (
            self.packed_vision_owners
            and self.sequence_packing
            and vision_cp == 1
            and (self.fixed_vision_cp == 1 or self.dynamic_microbatches)
            and any(size > 1 for size in layout)
        ):
            offsets = vision.patch_offsets
            patch_counts = tuple(b - a for a, b in zip(offsets, offsets[1:]))
            owners = ShardedVisionOwners.from_plan(
                plan.groups,
                self.rank,
                lengths,
                patch_counts,
                vision.spatial_merge_size,
                input_ids,
                vision.visual_token_id,
                row_counts=vision.merged_token_counts,
            )
            if owners is not None:
                source_samples = owners.source_samples

        payload = self.adapter.slice_vision_payload(
            batch,
            vision,
            source_samples,
            samples,
            self.model_config,
            include_source_grid=(transfer is not None or owners is not None),
        )
        return DHPTextBatch(
            local_input,
            local_labels,
            context,
            valid_tokens,
            layout,
            pixel_values_videos=payload.get("pixel_values_videos"),
            video_grid_thw=payload.get("video_grid_thw"),
            attention_mask=mask,
            source_grid=payload.get("source_grid"),
            vision_transfer=transfer,
            replicated_vision=vision_cp == 1 and owners is None,
            segment_lengths=segment_lengths,
            sample_indices=samples,
            vision_owners=owners,
            position_ids=rope,
            visual_positions=visual_positions,
            video_grid_tuples=payload.get("video_grid_tuples"),
            source_grid_tuples=payload.get("source_grid_tuples"),
            modality_inputs=payload.get("modality_inputs"),
        )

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
