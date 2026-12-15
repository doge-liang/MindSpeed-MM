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

"""Shared helpers for remapping Transformer layer axes in distributed checkpoints."""

from dataclasses import replace

from megatron.core.dist_checkpointing.mapping import (
    ShardedObject,
    ShardedTensor,
    ShardedTensorFactory,
)


def remap_layer_axis(
    value,
    *,
    target_offset,
    num_layers,
    source_offset=None,
    require_layer_axis=False,
):
    """Remap the leading checkpoint axis, including nested factory outputs."""
    if isinstance(value, dict):
        return {
            key: remap_layer_axis(
                item,
                target_offset=target_offset,
                num_layers=num_layers,
                source_offset=source_offset,
                require_layer_axis=require_layer_axis,
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            remap_layer_axis(
                item,
                target_offset=target_offset,
                num_layers=num_layers,
                source_offset=source_offset,
                require_layer_axis=require_layer_axis,
            )
            for item in value
        ]
    if isinstance(value, ShardedTensorFactory):
        original_build_fn = value.build_fn

        def remapped_build_fn(key, data, replica_id, flattened_range):
            built = original_build_fn(key, data, replica_id, flattened_range)
            return remap_layer_axis(
                built,
                target_offset=target_offset,
                num_layers=num_layers,
                source_offset=source_offset,
                require_layer_axis=require_layer_axis,
            )

        return replace(value, build_fn=remapped_build_fn)
    if not isinstance(value, (ShardedObject, ShardedTensor)):
        return value
    if isinstance(value, ShardedTensor) and value.prepend_axis_num < 1:
        if require_layer_axis:
            raise ValueError(f"checkpoint shard is missing its layer axis: {value.key}")
        return value

    global_shape = list(value.global_shape)
    global_offset = list(value.global_offset)
    global_shape[0] = num_layers
    if source_offset is None:
        global_offset[0] = target_offset
    else:
        global_offset[0] += target_offset - source_offset
    replacement_fields = {
        "global_shape": tuple(global_shape),
        "global_offset": tuple(global_offset),
    }
    if isinstance(value, ShardedTensor):
        axis_fragmentations = list(value.axis_fragmentations)
        axis_fragmentations[0] = num_layers
        replacement_fields["axis_fragmentations"] = tuple(axis_fragmentations)
    return replace(value, **replacement_fields)
