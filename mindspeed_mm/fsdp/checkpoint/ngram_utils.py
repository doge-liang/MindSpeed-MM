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

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import List, Optional, Set, Tuple

from safetensors import safe_open
import torch
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from mindspeed_mm.fsdp.checkpoint.hf_utils import _read_hf_index, _resolve_leaf, read_hf_tensor_shape
from mindspeed_mm.fsdp.log import print_rank

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StreamingLoadSpec:
    """Map numerically ordered HF row shards to one model parameter."""

    target_key: str
    source_keys: Tuple[str, ...]


def qwen_ngram_load_specs(hf_dir: str) -> List[StreamingLoadSpec]:
    """Map each PLE layer to its numerically ordered HF row shards."""
    with (Path(hf_dir) / "config.json").open(encoding="utf-8") as stream:
        config = json.load(stream)
    text_config = config.get("text_config", config)
    ple_layer_ids = text_config.get("ple_layer_ids") or []
    split_ngram_parts = int(text_config.get("split_ngram_parts") or 0)

    specs = []
    for layer_id in ple_layer_ids:
        layer_idx = int(layer_id) - 1
        if layer_idx < 0:
            raise ValueError(f"Qwen4 PLE layer ids are 1-based, got {layer_id}.")
        target_key = (
            f"model.language_model.layers.{layer_idx}.ple.ple_embedding."
            "ngram_embedding.weight"
        )
        source_prefix = target_key.removesuffix(".weight")
        source_keys = tuple(
            f"{source_prefix}.shard_{shard_idx}.weight"
            for shard_idx in range(split_ngram_parts)
        )
        specs.append(
            StreamingLoadSpec(target_key=target_key, source_keys=source_keys)
        )
    return specs


def load_local_ngram_weights(
    model: torch.nn.Module,
    hf_dir: str,
    specs: List[StreamingLoadSpec],
    param_names: Set[str],
) -> Set[str]:
    """Load Qwen PLE row shards into the local vocabulary window."""
    if not specs:
        return set()

    source = Path(hf_dir).resolve()
    weight_map = _read_hf_index(source)["weight_map"]
    shape_cache = {"weight_map": weight_map}
    consumed_source_keys = set()
    for spec in specs:
        if spec.target_key not in param_names:
            raise KeyError(f"Model has no streaming target parameter '{spec.target_key}'.")
        leaf_module, local_name = _resolve_leaf(model, spec.target_key)
        target = leaf_module._parameters[local_name].data
        source_keys = spec.source_keys
        if not any(key in weight_map for key in source_keys) and spec.target_key in weight_map:
            source_keys = (spec.target_key,)
        shards = []
        for key in source_keys:
            shape = read_hf_tensor_shape(source, key, shape_cache)
            shards.append((key, source / weight_map[key], tuple(shape)))
        _stream_concat_rows_into_local_tensor(
            target=target,
            shards=shards,
            target_key=spec.target_key,
            # A host-resident vocab window keeps the table's global row ids, not window-local ones.
            row_offset=int(getattr(leaf_module, "_vp_vocab_start_index", 0)),
            row_total=int(getattr(leaf_module, "num_embeddings", 0)) or None,
        )
        param_names.discard(spec.target_key)
        consumed_source_keys.update(source_keys)
        print_rank(
            logger.info,
            f"Streamed {len(source_keys)} HF tensors into local shard of '{spec.target_key}'.",
        )
    return consumed_source_keys


def _physical_local_tensor(tensor: torch.Tensor) -> torch.Tensor:
    while isinstance(tensor, DTensor):
        tensor = tensor.to_local()
    return tensor


def _stream_concat_rows_into_local_tensor(
    target: torch.Tensor,
    shards: List[Tuple[str, Path, Tuple[int, ...]]],
    target_key: str,
    row_offset: int = 0,
    row_total: Optional[int] = None,
) -> None:
    """Copy only this rank's row/column window from concatenated safetensors."""
    source_infos = []
    global_rows = 0
    trailing_shape = None
    for source_key, path, shape in shards:
        if not shape:
            raise ValueError(f"Streaming source tensor '{source_key}' must have at least one dimension.")
        if trailing_shape is None:
            trailing_shape = shape[1:]
        elif shape[1:] != trailing_shape:
            raise ValueError(
                f"Streaming source tensor '{source_key}' has trailing shape {shape[1:]}, "
                f"expected {trailing_shape}."
            )
        source_infos.append((source_key, path, global_rows, shape))
        global_rows += shape[0]

    expected_shape = (global_rows, *(trailing_shape or ()))
    if tuple(target.shape) != expected_shape:
        # ``target`` may be one rank's row window of a sharded table: the caller then reports the
        # table's global row count, and only the trailing dimensions have to match.
        if row_total is None or row_total != expected_shape[0] or tuple(target.shape[1:]) != expected_shape[1:]:
            raise ValueError(
                f"Streaming sources for '{target_key}' form shape {expected_shape}, "
                f"but the model parameter has shape {tuple(target.shape)}."
            )

    if isinstance(target, DTensor):
        local_shape, global_offset = compute_local_shape_and_global_offset(
            target.shape,
            target.device_mesh,
            target.placements,
        )
    else:
        # A host-resident vocab window is a plain CPU tensor holding this rank's rows, so its rows
        # start at the window's global offset rather than at 0.
        local_shape = tuple(target.shape)
        global_offset = (row_offset,) + (0,) * (target.ndim - 1)

    local_target = _physical_local_tensor(target)
    if tuple(local_target.shape) != tuple(local_shape):
        raise RuntimeError(
            f"Local storage shape for '{target_key}' is {tuple(local_target.shape)}, "
            f"but DTensor metadata reports {tuple(local_shape)}."
        )
    if local_target.is_meta:
        raise RuntimeError(f"Streaming target '{target_key}' is still on the meta device.")

    local_row_start = global_offset[0]
    local_row_end = local_row_start + local_shape[0]
    if local_row_start < 0 or local_row_end > global_rows:
        raise ValueError(f"Local row window for '{target_key}' is outside the checkpoint table.")
    copied_rows = 0
    for source_key, path, source_row_start, source_shape in source_infos:
        source_row_end = source_row_start + source_shape[0]
        overlap_start = max(local_row_start, source_row_start)
        overlap_end = min(local_row_end, source_row_end)
        if overlap_start >= overlap_end:
            continue

        source_slices = [
            slice(overlap_start - source_row_start, overlap_end - source_row_start)
        ]
        source_slices.extend(
            slice(offset, offset + size)
            for offset, size in zip(global_offset[1:], local_shape[1:])
        )
        with safe_open(path, framework="pt", device="cpu") as f:
            fragment = f.get_slice(source_key)[tuple(source_slices)]

        destination = [
            slice(overlap_start - local_row_start, overlap_end - local_row_start)
        ]
        destination.extend(slice(None) for _ in local_shape[1:])
        local_target[tuple(destination)].copy_(
            fragment.to(device=local_target.device, dtype=local_target.dtype)
        )
        copied_rows += overlap_end - overlap_start

    if copied_rows != local_shape[0]:
        raise RuntimeError(
            f"Streaming load for '{target_key}' filled {copied_rows} of {local_shape[0]} local rows."
        )
