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

"""Model adapter protocol and registry for model-agnostic FSDP2 DHP."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - allow registry/metadata tests without torch
    torch = None  # type: ignore[assignment]

if TYPE_CHECKING:
    import torch as _torch


@dataclass(frozen=True)
class DHPVisionMetadata:
    """Model-agnostic summary of visual payloads for one logical DHP batch."""

    patch_offsets: tuple[int, ...]
    merged_token_counts: tuple[int, ...]
    visual_token_id: int
    spatial_merge_size: int
    vision_cp: int | None
    mask_factors: tuple[float, ...] | None = None
    sample_metadata: tuple[Any, ...] = ()
    modality: str = "video"


@dataclass(frozen=True)
class _CachedQwenVideoSample:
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


class DHPModelAdapter:
    """Base adapter defining model-specific hooks for DHP routing and training.

    By default this adapter serves standard causal text-only LLMs (e.g. Llama,
    Qwen2/Qwen3 CausalLM) with 1D packed position IDs and no visual encoder.
    Multimodal or MoE model families subclass this adapter and register their
    ``model_id`` values via :func:`register_dhp_adapter`.
    """

    name: str = "text_only"
    supports_multimodal: bool = False
    supports_moe_aux_loss: bool = False

    def recompute_module_patterns(self, scope: str) -> list[str]:
        """Return FSDP activation checkpointing module globs for ``scope``."""
        if scope == "none":
            return []
        if scope == "vision":
            raise ValueError(f"DHP adapter '{self.name}' has no vision tower for recompute_scope='vision'")
        if scope in ("llm", "all"):
            return ["model.layers.{*}"]
        raise ValueError("DHP recompute_scope must be none, vision, llm, or all")

    def vision_module(self, unwrapped_model):
        """Return the vision submodule if present on ``unwrapped_model``."""
        return None

    def detect_vision_trainable(self, unwrapped_model) -> bool | None:
        """Inspect whether the model's vision tower is uniformly trainable or frozen."""
        visual = self.vision_module(unwrapped_model)
        if visual is None:
            return None
        flags = {p.requires_grad for p in visual.parameters()}
        return flags.pop() if len(flags) == 1 else None

    def extra_batch_keys(self) -> frozenset[str]:
        """Additional optional keys permitted in raw DHP host batches."""
        return frozenset()

    def requires_host_staging(self, batch: dict) -> bool:
        """Whether raw batch tensors should be staged on CPU before routing."""
        return False

    def inspect_vision(
        self,
        batch: dict,
        lengths: tuple[int, ...],
        model_config,
        *,
        world_size: int,
        fixed_vision_cp: int | None,
        dynamic_microbatches: bool,
        cache_rope_index: bool,
    ) -> DHPVisionMetadata | None:
        """Validate multimodal payloads and extract per-sample vision metadata."""
        return None

    def merge_modality_chunks(self, raw_batches: list[dict], merged: dict) -> dict:
        """Merge model-specific modality fields across chunks in a dynamic DHP step."""
        return merged

    def fingerprint_modality(self, fingerprint, batch: dict, vision_meta: DHPVisionMetadata | None) -> None:
        """Update the cross-rank batch agreement hash with modality payloads."""
        return None

    def build_packed_position_ids(
        self,
        input_ids: torch.Tensor,
        lengths: tuple[int, ...],
        samples: tuple[int, ...],
        padded: tuple[int, ...],
        cp_size: int,
        vision_meta: DHPVisionMetadata | None,
        model_config,
        *,
        cache_rope_index: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Build packed position_ids (and optional CP=1 visual positions) on host.

        For plain text CausalLMs with a HuggingFace config, produce 2D
        ``[1, sum(padded)]`` segment-reset position IDs so packed sequences do
        not inherit the previous sample's RoPE offset. When ``model_config`` is
        omitted (e.g. lightweight synthetic tests), return ``(None, None)`` so
        callers without a ``position_ids`` parameter remain unaffected.
        """
        if not cache_rope_index or model_config is None:
            return None, None
        positions = torch.zeros((1, sum(padded)), dtype=input_ids.dtype)
        offset = 0
        for row, width in zip(samples, padded, strict=True):
            length = lengths[row]
            positions[0, offset:offset + length] = torch.arange(length, dtype=input_ids.dtype)
            offset += width
        return positions, None

    def slice_vision_payload(
        self,
        batch: dict,
        vision_meta: DHPVisionMetadata,
        source_samples: tuple[int, ...],
        target_samples: tuple[int, ...],
        model_config,
        *,
        include_source_grid: bool = False,
    ) -> dict[str, Any]:
        """Slice or lazily load rank-local visual payloads for one routed microbatch."""
        raise NotImplementedError(f"DHP adapter '{self.name}' does not support visual payloads")


class TextOnlyDHPAdapter(DHPModelAdapter):
    """Default DHP adapter for standard causal text-only LLMs."""

    name = "text_only"
    supports_multimodal = False
    supports_moe_aux_loss = False


class TextMoeDHPAdapter(TextOnlyDHPAdapter):
    """DHP adapter for causal text-only MoE LLMs with router auxiliary loss."""

    name = "text_moe"
    supports_moe_aux_loss = True


class Qwen3VLDHPAdapter(DHPModelAdapter):
    """DHP adapter for the Qwen3-VL family (dense and MoE)."""

    name = "qwen3_vl"
    supports_multimodal = True
    supports_moe_aux_loss = False

    def __init__(self, *, name: str = "qwen3_vl", supports_moe_aux_loss: bool = False):
        self.name = name
        self.supports_moe_aux_loss = supports_moe_aux_loss

    def recompute_module_patterns(self, scope: str) -> list[str]:
        if scope == "none":
            return []
        if scope not in ("vision", "llm", "all"):
            raise ValueError("DHP recompute_scope must be none, vision, llm, or all")
        patterns = []
        if scope in ("vision", "all"):
            patterns.append("model.visual.blocks.{*}")
        if scope in ("llm", "all"):
            patterns.append("model.language_model.layers.{*}")
        return patterns

    def vision_module(self, unwrapped_model):
        return getattr(getattr(unwrapped_model, "model", None), "visual", None)

    def extra_batch_keys(self) -> frozenset[str]:
        return frozenset({
            "pixel_values_videos",
            "video_grid_thw",
            "video_pixel_loader",
            "video_pixel_digests",
        })

    def requires_host_staging(self, batch: dict) -> bool:
        return batch.get("pixel_values_videos") is not None or batch.get("video_pixel_loader") is not None

    def inspect_vision(
        self,
        batch: dict,
        lengths: tuple[int, ...],
        model_config,
        *,
        world_size: int,
        fixed_vision_cp: int | None,
        dynamic_microbatches: bool,
        cache_rope_index: bool,
    ) -> DHPVisionMetadata | None:
        pixels = batch.get("pixel_values_videos")
        loader = batch.get("video_pixel_loader")
        grid = batch.get("video_grid_thw")
        cfg = model_config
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
            return None
        if (pixels is None and loader is None) or grid is None or cfg is None:
            raise ValueError(
                "DHP video routing requires pixel_values_videos (or video_pixel_loader), "
                "video_grid_thw and the model config"
            )
        if grid.dtype not in (torch.int32, torch.int64) or grid.shape != (len(lengths), 3):
            raise ValueError("DHP video batches require one integer video_grid_thw row per input sample")
        vision = cfg.vision_config
        patch_dim = vision.in_channels * vision.temporal_patch_size * vision.patch_size ** 2
        if pixels is not None and (pixels.ndim != 2 or pixels.shape[1] != patch_dim or not pixels.is_floating_point()):
            raise ValueError(f"DHP video patches must have floating shape [total_patches, {patch_dim}]")
        vision_cp = fixed_vision_cp
        if vision_cp is None:
            if dynamic_microbatches:
                vision_cp = 1
            else:
                vision_cp = world_size // len(lengths) if world_size % len(lengths) == 0 else 1

        from mindspeed_mm.fsdp.distributed.context_parallel.dhp_cost import qwen_video_mask_factor

        offsets = [0]
        merged_counts = []
        mask_factors = []
        merge = vision.spatial_merge_size
        video_samples = []
        for row, length, grid_values in zip(batch["input_ids"], lengths, grid.tolist(), strict=True):
            grid_tuple = tuple(grid_values)
            t, h, w = grid_tuple
            if min(t, h, w) <= 0 or h % merge or w % merge:
                raise ValueError("Invalid DHP video_grid_thw for the model's spatial merge size")
            if h * w < vision_cp:
                if fixed_vision_cp is not None:
                    raise ValueError(
                        f"Video segment has {h * w} spatial patches for fixed_vision_cp={vision_cp}; "
                        "spatial Ring TND needs a nonempty segment on every rank. Use CP1 or auto."
                    )
                vision_cp = 1
            ids = row[:length]
            starts = (ids == cfg.vision_start_token_id).nonzero().flatten()
            ends = (ids == cfg.vision_end_token_id).nonzero().flatten()
            positions = (ids == cfg.video_token_id).nonzero().flatten()
            frame_tokens = (h // merge) * (w // merge)
            if (
                starts.numel() != t
                or positions.numel() != t * frame_tokens
                or not torch.equal(ends, starts + frame_tokens + 1)
                or (ids == cfg.image_token_id).any().item()
            ):
                raise ValueError("DHP video placeholders do not match the sample's video grid")
            frame_positions = starts[:, None] + torch.arange(1, frame_tokens + 1, device=ids.device)
            if not torch.equal(positions, frame_positions.flatten()):
                raise ValueError("DHP video placeholders must be contiguous within each temporal grid slice")
            patch_count = t * h * w
            offsets.append(offsets[-1] + patch_count)
            merged_counts.append(t * frame_tokens)
            eta = qwen_video_mask_factor(length, grid_tuple)
            mask_factors.append(eta)
            if cache_rope_index:
                rope = compute_qwen3vl_video_rope_index(
                    ids, length, grid_tuple, cfg, video_starts=tuple(starts.tolist())
                )
                video_samples.append(_CachedQwenVideoSample(grid_tuple, eta, positions, rope))
        if pixels is not None and offsets[-1] != pixels.shape[0]:
            raise ValueError("DHP video patch count does not match video_grid_thw")
        return DHPVisionMetadata(
            patch_offsets=tuple(offsets),
            merged_token_counts=tuple(merged_counts),
            visual_token_id=cfg.video_token_id,
            spatial_merge_size=merge,
            vision_cp=vision_cp,
            mask_factors=tuple(mask_factors),
            sample_metadata=tuple(video_samples),
            modality="video",
        )

    def merge_modality_chunks(self, raw_batches: list[dict], merged: dict) -> dict:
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

    def fingerprint_modality(self, fingerprint, batch: dict, vision_meta: DHPVisionMetadata | None) -> None:
        if vision_meta is not None:
            tensors = [batch["video_grid_thw"]]
            if batch.get("pixel_values_videos") is not None:
                tensors.append(batch["pixel_values_videos"])
            for tensor in tensors:
                fingerprint.update(str((tensor.dtype, tuple(tensor.shape))).encode())
                fingerprint.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy())
        digests = batch.get("video_pixel_digests")
        if digests is not None:
            fingerprint.update(repr(tuple(digests)).encode())

    def build_packed_position_ids(
        self,
        input_ids: torch.Tensor,
        lengths: tuple[int, ...],
        samples: tuple[int, ...],
        padded: tuple[int, ...],
        cp_size: int,
        vision_meta: DHPVisionMetadata | None,
        model_config,
        *,
        cache_rope_index: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not cache_rope_index or model_config is None:
            return None, None
        positions = torch.ones((3, 1, sum(padded)), dtype=input_ids.dtype)
        visual = []
        offset = 0
        cached_samples = vision_meta.sample_metadata if vision_meta is not None else ()
        for row, width in zip(samples, padded, strict=True):
            length = lengths[row]
            if cached_samples:
                sample = cached_samples[row]
                rope = sample.rope_3xL
                if cp_size == 1:
                    visual.append(sample.visual_positions_1d + offset if offset else sample.visual_positions_1d)
            else:
                rope = compute_qwen3vl_video_rope_index(input_ids[row], length, None, model_config)
            positions[:, 0, offset:offset + length] = rope
            offset += width
        visual_positions = None
        if visual:
            visual_positions = visual[0] if len(visual) == 1 else torch.cat(visual)
        return positions, visual_positions

    def slice_vision_payload(
        self,
        batch: dict,
        vision_meta: DHPVisionMetadata,
        source_samples: tuple[int, ...],
        target_samples: tuple[int, ...],
        model_config,
        *,
        include_source_grid: bool = False,
    ) -> dict[str, Any]:
        offsets = vision_meta.patch_offsets
        loader = batch.get("video_pixel_loader")
        if loader is not None:
            pixels = loader(tuple(source_samples))
            if not isinstance(pixels, torch.Tensor):
                raise ValueError("DHP video_pixel_loader must return a torch.Tensor")
            pixels = pixels.detach().cpu()
            vision = model_config.vision_config
            patch_dim = vision.in_channels * vision.temporal_patch_size * vision.patch_size ** 2
            expected_rows = sum(offsets[i + 1] - offsets[i] for i in source_samples)
            if pixels.ndim != 2 or pixels.shape != (expected_rows, patch_dim) or not pixels.is_floating_point():
                raise ValueError(
                    f"DHP video_pixel_loader returned shape {tuple(pixels.shape)} dtype {pixels.dtype}, "
                    f"expected floating [{expected_rows}, {patch_dim}]"
                )
        else:
            patches = batch["pixel_values_videos"]
            pixels = torch.cat([patches[offsets[i]:offsets[i + 1]] for i in source_samples])
        grid = batch["video_grid_thw"][list(target_samples)]
        cached = vision_meta.sample_metadata
        video_grid_tuples = (
            tuple(cached[i].grid for i in target_samples) if cached else tuple(map(tuple, grid.tolist()))
        )
        source_grid = None
        source_grid_tuples = None
        if include_source_grid:
            source_grid = batch["video_grid_thw"][list(source_samples)].clone()
            source_grid_tuples = (
                tuple(cached[i].grid for i in source_samples) if cached else tuple(map(tuple, source_grid.tolist()))
            )
        return {
            "pixel_values_videos": pixels,
            "video_grid_thw": grid,
            "source_grid": source_grid,
            "video_grid_tuples": video_grid_tuples,
            "source_grid_tuples": source_grid_tuples,
        }


class LlavaImageDHPAdapter(DHPModelAdapter):
    """DHP adapter for standard HuggingFace LLaVA-style image VLMs (4D pixel_values, 1D RoPE, no DeepStack)."""

    name = "llava"
    supports_multimodal = True
    supports_moe_aux_loss = False

    def recompute_module_patterns(self, scope: str) -> list[str]:
        if scope == "none":
            return []
        if scope not in ("vision", "llm", "all"):
            raise ValueError("DHP recompute_scope must be none, vision, llm, or all")
        patterns = []
        if scope in ("vision", "all"):
            patterns.append("model.vision_tower.vision_model.encoder.layers.{*}")
        if scope in ("llm", "all"):
            patterns.append("model.language_model.layers.{*}")
        return patterns

    def vision_module(self, unwrapped_model):
        return getattr(getattr(unwrapped_model, "model", None), "vision_tower", None)

    def extra_batch_keys(self) -> frozenset[str]:
        return frozenset({"pixel_values", "image_sizes"})

    def requires_host_staging(self, batch: dict) -> bool:
        return batch.get("pixel_values") is not None

    @staticmethod
    def _tokens_per_image(model_config) -> int:
        vision = model_config.vision_config
        grid_side = vision.image_size // vision.patch_size
        tokens = grid_side * grid_side
        strategy = getattr(model_config, "vision_feature_select_strategy", "default")
        if strategy == "full":
            tokens += 1
        return tokens

    def inspect_vision(
        self,
        batch: dict,
        lengths: tuple[int, ...],
        model_config,
        *,
        world_size: int,
        fixed_vision_cp: int | None,
        dynamic_microbatches: bool,
        cache_rope_index: bool,
    ) -> DHPVisionMetadata | None:
        pixels = batch.get("pixel_values")
        if pixels is None:
            if model_config is not None and hasattr(model_config, "image_token_id"):
                for row, length in zip(batch["input_ids"], lengths):
                    if (row[:length] == model_config.image_token_id).any().item():
                        raise ValueError("DHP LLaVA image placeholders require pixel_values")
            return None
        if model_config is None:
            raise ValueError("DHP LLaVA image routing requires model_config")
        if pixels.ndim != 4 or not pixels.is_floating_point():
            raise ValueError("DHP LLaVA pixel_values must be a 4D floating tensor [num_images, C, H, W]")
        tokens_per_image = self._tokens_per_image(model_config)
        image_token_id = model_config.image_token_id
        offsets = [0]
        merged_counts = []
        for row, length in zip(batch["input_ids"], lengths, strict=True):
            count = int((row[:length] == image_token_id).sum().item())
            if count == 0 or count % tokens_per_image != 0:
                raise ValueError(
                    f"DHP LLaVA sample has {count} image placeholders; expected a positive multiple of {tokens_per_image}"
                )
            num_images = count // tokens_per_image
            offsets.append(offsets[-1] + num_images)
            merged_counts.append(count)
        if offsets[-1] != pixels.shape[0]:
            raise ValueError(
                f"DHP LLaVA pixel_values count {pixels.shape[0]} does not match placeholders ({offsets[-1]} images)"
            )
        image_sizes = batch.get("image_sizes")
        if image_sizes is not None and image_sizes.shape[0] != pixels.shape[0]:
            raise ValueError("DHP LLaVA image_sizes must match pixel_values batch dimension")
        if fixed_vision_cp not in (None, 1):
            raise ValueError("DHP LLaVA image tower uses vision_cp=1")
        return DHPVisionMetadata(
            patch_offsets=tuple(offsets),
            merged_token_counts=tuple(merged_counts),
            visual_token_id=image_token_id,
            spatial_merge_size=1,
            vision_cp=1,
            mask_factors=None,
            sample_metadata=(),
            modality="image",
        )

    def merge_modality_chunks(self, raw_batches: list[dict], merged: dict) -> dict:
        has_pixels = [b.get("pixel_values") is not None for b in raw_batches]
        if any(has_pixels):
            if not all(has_pixels):
                raise ValueError("Cannot mix image and text-only chunks within one dynamic DHP step")
            merged["pixel_values"] = torch.cat([b["pixel_values"] for b in raw_batches], dim=0)
        has_sizes = [b.get("image_sizes") is not None for b in raw_batches]
        if any(has_sizes):
            if not all(has_sizes):
                raise ValueError("All chunks in a dynamic DHP step must agree on image_sizes")
            merged["image_sizes"] = torch.cat([b["image_sizes"] for b in raw_batches], dim=0)
        return merged

    def fingerprint_modality(self, fingerprint, batch: dict, vision_meta: DHPVisionMetadata | None) -> None:
        if vision_meta is not None:
            for key in ("pixel_values", "image_sizes"):
                tensor = batch.get(key)
                if tensor is not None:
                    fingerprint.update(str((key, tensor.dtype, tuple(tensor.shape))).encode())
                    fingerprint.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy())

    def slice_vision_payload(
        self,
        batch: dict,
        vision_meta: DHPVisionMetadata,
        source_samples: tuple[int, ...],
        target_samples: tuple[int, ...],
        model_config,
        *,
        include_source_grid: bool = False,
    ) -> dict[str, Any]:
        offsets = vision_meta.patch_offsets
        pixels = torch.cat([batch["pixel_values"][offsets[i]:offsets[i + 1]] for i in source_samples], dim=0)
        modality_inputs: dict[str, Any] = {"pixel_values": pixels}
        if batch.get("image_sizes") is not None:
            modality_inputs["image_sizes"] = torch.cat(
                [batch["image_sizes"][offsets[i]:offsets[i + 1]] for i in source_samples], dim=0
            )
        return {"modality_inputs": modality_inputs}


class Glm4vDHPAdapter(DHPModelAdapter):
    """DHP adapter for GLM-4.5V (glm4v_moe): single-output ViT (no DeepStack), 3D RoPE, MoE."""

    name = "glm4v_moe"
    supports_multimodal = True
    supports_moe_aux_loss = True

    def recompute_module_patterns(self, scope: str) -> list[str]:
        if scope == "none":
            return []
        if scope not in ("vision", "llm", "all"):
            raise ValueError("DHP recompute_scope must be none, vision, llm, or all")
        patterns = []
        if scope in ("vision", "all"):
            patterns.append("model.visual.blocks.{*}")
        if scope in ("llm", "all"):
            patterns.append("model.language_model.layers.{*}")
        return patterns

    def vision_module(self, unwrapped_model):
        return getattr(getattr(unwrapped_model, "model", None), "visual", None)

    def extra_batch_keys(self) -> frozenset[str]:
        return frozenset({"pixel_values", "image_grid_thw"})

    def requires_host_staging(self, batch: dict) -> bool:
        return batch.get("pixel_values") is not None

    def inspect_vision(
        self,
        batch: dict,
        lengths: tuple[int, ...],
        model_config,
        *,
        world_size: int,
        fixed_vision_cp: int | None,
        dynamic_microbatches: bool,
        cache_rope_index: bool,
    ) -> DHPVisionMetadata | None:
        from mindspeed_mm.fsdp.distributed.context_parallel.dhp_cost import qwen_video_mask_factor

        pixels = batch.get("pixel_values")
        grid = batch.get("image_grid_thw")
        if pixels is None and grid is None:
            if model_config is not None and hasattr(model_config, "image_token_id"):
                for row, length in zip(batch["input_ids"], lengths):
                    if (row[:length] == model_config.image_token_id).any().item():
                        raise ValueError("DHP GLM-4V image placeholders require pixel_values and image_grid_thw")
            return None
        if pixels is None or grid is None or model_config is None:
            raise ValueError("DHP GLM-4V image routing requires pixel_values, image_grid_thw, and model_config")
        if grid.dtype not in (torch.int32, torch.int64) or grid.shape != (len(lengths), 3):
            raise ValueError("DHP GLM-4V image batches require one integer image_grid_thw row per input sample")
        vision = model_config.vision_config
        patch_dim = vision.in_channels * vision.temporal_patch_size * vision.patch_size ** 2
        if pixels.ndim != 2 or pixels.shape[1] != patch_dim or not pixels.is_floating_point():
            raise ValueError(f"DHP GLM-4V image patches must have floating shape [total_patches, {patch_dim}]")
        if fixed_vision_cp not in (None, 1):
            raise ValueError("DHP GLM-4V currently uses vision_cp=1")

        merge = vision.spatial_merge_size
        image_token_id = model_config.image_token_id
        offsets = [0]
        merged_counts = []
        mask_factors = []
        for row, length, grid_values in zip(batch["input_ids"], lengths, grid.tolist(), strict=True):
            t, h, w = tuple(grid_values)
            if min(t, h, w) <= 0 or h % merge or w % merge:
                raise ValueError("Invalid DHP GLM-4V image_grid_thw for spatial_merge_size")
            expected_tokens = t * (h // merge) * (w // merge)
            actual_tokens = int((row[:length] == image_token_id).sum().item())
            if actual_tokens != expected_tokens:
                raise ValueError(
                    f"DHP GLM-4V image placeholders ({actual_tokens}) do not match image_grid_thw ({expected_tokens})"
                )
            offsets.append(offsets[-1] + t * h * w)
            merged_counts.append(expected_tokens)
            mask_factors.append(qwen_video_mask_factor(length, (t, h, w)))
        if offsets[-1] != pixels.shape[0]:
            raise ValueError("DHP GLM-4V image patch count does not match image_grid_thw")
        return DHPVisionMetadata(
            patch_offsets=tuple(offsets),
            merged_token_counts=tuple(merged_counts),
            visual_token_id=image_token_id,
            spatial_merge_size=merge,
            vision_cp=1,
            mask_factors=tuple(mask_factors),
            sample_metadata=(),
            modality="image",
        )

    def merge_modality_chunks(self, raw_batches: list[dict], merged: dict) -> dict:
        has_grid = [b.get("image_grid_thw") is not None for b in raw_batches]
        has_pixels = [b.get("pixel_values") is not None for b in raw_batches]
        if any(has_grid) or any(has_pixels):
            if not (all(has_grid) and all(has_pixels)):
                raise ValueError("All chunks in a dynamic GLM-4V DHP step must provide pixel_values and image_grid_thw")
            merged["image_grid_thw"] = torch.cat([b["image_grid_thw"] for b in raw_batches], dim=0)
            merged["pixel_values"] = torch.cat([b["pixel_values"] for b in raw_batches], dim=0)
        return merged

    def fingerprint_modality(self, fingerprint, batch: dict, vision_meta: DHPVisionMetadata | None) -> None:
        if vision_meta is not None:
            for key in ("image_grid_thw", "pixel_values"):
                tensor = batch[key]
                fingerprint.update(str((key, tensor.dtype, tuple(tensor.shape))).encode())
                fingerprint.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy())

    def build_packed_position_ids(
        self,
        input_ids: torch.Tensor,
        lengths: tuple[int, ...],
        samples: tuple[int, ...],
        padded: tuple[int, ...],
        cp_size: int,
        vision_meta: DHPVisionMetadata | None,
        model_config,
        *,
        cache_rope_index: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        # Delegate 3D RoPE construction to Glm4vMoeModel.get_rope_index per packed segment.
        return None, None

    def slice_vision_payload(
        self,
        batch: dict,
        vision_meta: DHPVisionMetadata,
        source_samples: tuple[int, ...],
        target_samples: tuple[int, ...],
        model_config,
        *,
        include_source_grid: bool = False,
    ) -> dict[str, Any]:
        offsets = vision_meta.patch_offsets
        patches = batch["pixel_values"]
        pixels = torch.cat([patches[offsets[i]:offsets[i + 1]] for i in source_samples], dim=0)
        grid = batch["image_grid_thw"][list(target_samples)].clone()
        source_grid = batch["image_grid_thw"][list(source_samples)].clone() if include_source_grid else None
        return {
            "source_grid": source_grid,
            "modality_inputs": {
                "pixel_values": pixels,
                "image_grid_thw": grid,
            },
        }


_DHP_ADAPTERS: dict[str, DHPModelAdapter] = {}
# Model families whose architectures cannot use standard Ring-Attention zigzag slicing
# (e.g., hybrid linear attention or bidirectional diffusion transformers).
_UNSUPPORTED_DHP_MODEL_IDS: dict[str, str] = {
    "qwen3_5": "linear-attention (GatedDeltaNet) layers are incompatible with Ring zigzag CP",
    "qwen3_5_moe": "linear-attention (GatedDeltaNet) layers are incompatible with Ring zigzag CP",
    "qwen3_8_moe": "linear-attention (GatedDeltaNet) layers are incompatible with Ring zigzag CP",
    "wan_video_vae": "diffusion VAE is not an autoregressive sequence model",
    "wan2_2_predictor": "bidirectional diffusion transformer is not supported by causal DHP",
    "wan2_2_container": "diffusion pipeline is not supported by causal DHP",
}


def register_dhp_adapter(model_id: str, adapter: DHPModelAdapter) -> DHPModelAdapter:
    """Register a DHP model adapter under ``model_id``."""
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("DHP adapter model_id must be a non-empty string")
    if not isinstance(adapter, DHPModelAdapter):
        raise TypeError("DHP adapter must inherit from DHPModelAdapter")
    _DHP_ADAPTERS[model_id] = adapter
    return adapter


def registered_dhp_adapters() -> tuple[str, ...]:
    """Return sorted registered DHP adapter model_ids."""
    return tuple(sorted(_DHP_ADAPTERS))


def _is_qwen3vl_like_config(model_config) -> bool:
    if model_config is None:
        return False
    model_type = getattr(model_config, "model_type", "")
    if isinstance(model_type, str) and model_type.startswith("qwen3_vl"):
        return True
    return hasattr(model_config, "vision_config") and hasattr(model_config, "video_token_id")


def resolve_dhp_adapter(model_id: str | None = None, model_config=None) -> DHPModelAdapter:
    """Resolve the DHPModelAdapter for a ``model_id`` and/or HF ``model_config``."""
    if model_id in _UNSUPPORTED_DHP_MODEL_IDS:
        raise ValueError(
            f"DHP does not support model_id={model_id!r}: {_UNSUPPORTED_DHP_MODEL_IDS[model_id]}"
        )
    if model_id is not None and model_id in _DHP_ADAPTERS:
        return _DHP_ADAPTERS[model_id]
    model_type = getattr(model_config, "model_type", "") if model_config is not None else ""
    if isinstance(model_type, str) and model_type in _DHP_ADAPTERS:
        return _DHP_ADAPTERS[model_type]
    if _is_qwen3vl_like_config(model_config):
        model_type = getattr(model_config, "model_type", "")
        if isinstance(model_type, str) and "moe" in model_type:
            return _DHP_ADAPTERS["qwen3_vl_moe"]
        return _DHP_ADAPTERS["qwen3_vl"]
    if model_config is not None and getattr(model_config, "vision_config", None) is not None:
        raise ValueError(
            f"No DHPModelAdapter registered for multimodal model_id={model_id!r} "
            f"(registered: {', '.join(registered_dhp_adapters())}). "
            "Register a DHPModelAdapter via register_dhp_adapter() before enabling DHP."
        )
    if model_id is None or model_id == "":
        return _DHP_ADAPTERS["text_only"]
    # Allow explicit text_only/text_moe or HuggingFace CausalLM identifiers without vision_config.
    if model_config is not None:
        text_cfg = getattr(model_config, "text_config", model_config)
        if getattr(text_cfg, "num_experts", None) or getattr(text_cfg, "num_local_experts", None):
            return _DHP_ADAPTERS["text_moe"]
    return _DHP_ADAPTERS["text_only"]


# Register built-in adapters.
register_dhp_adapter("text_only", TextOnlyDHPAdapter())
register_dhp_adapter("text_moe", TextMoeDHPAdapter())
register_dhp_adapter("qwen3_vl", Qwen3VLDHPAdapter(name="qwen3_vl", supports_moe_aux_loss=False))
register_dhp_adapter("qwen3_vl_moe", Qwen3VLDHPAdapter(name="qwen3_vl_moe", supports_moe_aux_loss=True))
register_dhp_adapter("llava", LlavaImageDHPAdapter())
register_dhp_adapter("glm4v_moe", Glm4vDHPAdapter())
