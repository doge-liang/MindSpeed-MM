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

"""Independent Q/K/V LoRA adapters for Megatron's fused QKV projection."""

import math

import torch
from torch import nn


_QKV_PROJECTIONS = ("q", "k", "v")


def _projection_sizes(config):
    """Return the unfused Hugging Face Q, K and V output dimensions."""
    head_dim = config.kv_channels
    return {
        "q": config.num_attention_heads * head_dim,
        "k": config.num_query_groups * head_dim,
        "v": config.num_query_groups * head_dim,
    }


def interleave_qkv(query, key, value, num_query_groups):
    """Pack separate Q/K/V tensors into Megatron's grouped QKV layout."""
    query_per_group = query.shape[-1] // num_query_groups
    key_per_group = key.shape[-1] // num_query_groups
    value_per_group = value.shape[-1] // num_query_groups
    leading_shape = query.shape[:-1]

    query = query.reshape(*leading_shape, num_query_groups, query_per_group)
    key = key.reshape(*leading_shape, num_query_groups, key_per_group)
    value = value.reshape(*leading_shape, num_query_groups, value_per_group)
    return torch.cat((query, key, value), dim=-1).flatten(-2)


def _new_linear(in_features, out_features, reference_weight):
    return nn.Linear(
        in_features,
        out_features,
        bias=False,
        device=reference_weight.device,
        dtype=reference_weight.dtype,
    )


def _new_column_parallel_linear(reference_linear, in_features, out_features):
    """Create a sharded B matrix that synchronizes its replicated A gradient."""
    if reference_linear.gather_output:
        raise ValueError(
            "Independent fused-QKV LoRA requires sharded ColumnParallelLinear "
            "outputs when tensor parallelism is enabled"
        )
    return type(reference_linear)(
        input_size=in_features,
        output_size=out_features,
        config=reference_linear.config,
        init_method=nn.init.zeros_,
        bias=False,
        gather_output=False,
    )


def mark_sequence_parallel_lora_weights(layer):
    """Mark the replicated LoRA matrix for TP gradient synchronization."""
    sharded, replicated = (layer.lora_A, layer.lora_B) if layer.is_parallel_a else (layer.lora_B, layer.lora_A)
    for name, parallel_linear in sharded.items():
        if parallel_linear.sequence_parallel and parallel_linear.config.tensor_model_parallel_size > 1:
            setattr(replicated[name].weight, "sequence_parallel", True)


def configure_split_qkv_lora(layer, config, dropout):
    """Replace one fused QKV adapter with independent official-style adapters."""
    tensor_parallel_size = getattr(config, "tensor_model_parallel_size", 1)
    sequence_parallel = tensor_parallel_size > 1 and getattr(
        config, "sequence_parallel", False
    )
    if tensor_parallel_size < 1:
        raise ValueError("Tensor parallel size must be positive")
    if config.num_query_groups % tensor_parallel_size != 0:
        raise ValueError(
            "Independent fused-QKV LoRA requires num_query_groups to be "
            "divisible by tensor parallel size"
        )
    if layer.is_parallel_a:
        raise TypeError("Fused QKV LoRA expects a ColumnParallelLinear base layer")

    projection_sizes = _projection_sizes(config)
    for projection, size in projection_sizes.items():
        if size % tensor_parallel_size != 0:
            raise ValueError(
                f"{projection.upper()} projection size {size} must be divisible by "
                f"tensor parallel size {tensor_parallel_size}"
            )
    expected_output_size = sum(projection_sizes.values())
    if layer.out_features != expected_output_size:
        raise ValueError(
            "Fused QKV output size does not match the attention config: "
            f"layer={layer.out_features}, config={expected_output_size}"
        )

    layer.lora_qkv_A = nn.ModuleDict()
    layer.lora_qkv_B = nn.ModuleDict()
    layer.lora_qkv_dropout = nn.ModuleDict()
    layer.lora_qkv_scaling = {}
    layer.lora_qkv_num_query_groups = (
        config.num_query_groups // tensor_parallel_size
    )
    layer.adapter_layer_names = tuple(layer.adapter_layer_names) + (
        "lora_qkv_A",
        "lora_qkv_B",
    )
    layer.other_param_names = tuple(layer.other_param_names) + (
        "lora_qkv_dropout",
        "lora_qkv_scaling",
    )

    for adapter_name in list(layer.lora_A.keys()):
        rank = layer.r[adapter_name]
        alpha = layer.lora_alpha[adapter_name]
        reference_weight = layer.lora_A[adapter_name].weight
        reference_b = layer.lora_B[adapter_name]

        adapter_a = nn.ModuleDict()
        adapter_b = nn.ModuleDict()
        adapter_dropout = nn.ModuleDict()
        for projection in _QKV_PROJECTIONS:
            lora_a = _new_linear(layer.in_features, rank, reference_weight)
            if sequence_parallel:
                setattr(lora_a.weight, "sequence_parallel", True)
            if tensor_parallel_size == 1:
                lora_b = _new_linear(
                    rank, projection_sizes[projection], reference_weight
                )
                nn.init.zeros_(lora_b.weight)
            else:
                lora_b = _new_column_parallel_linear(
                    reference_b,
                    rank,
                    projection_sizes[projection],
                )
            nn.init.kaiming_uniform_(lora_a.weight, a=math.sqrt(5))
            adapter_a[projection] = lora_a
            adapter_b[projection] = lora_b
            adapter_dropout[projection] = (
                nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
            )

        layer.lora_qkv_A[adapter_name] = adapter_a
        layer.lora_qkv_B[adapter_name] = adapter_b
        layer.lora_qkv_dropout[adapter_name] = adapter_dropout
        layer.lora_qkv_scaling[adapter_name] = alpha / rank

        del layer.lora_A[adapter_name]
        del layer.lora_B[adapter_name]
        del layer.lora_dropout[adapter_name]

    layer.split_qkv_lora_enabled = True


def _linear_tensor(module, tensor):
    output = module(tensor)
    return output[0] if isinstance(output, tuple) else output


def split_qkv_lora_forward(layer, x, *args, **kwargs):
    """Forward a fused base projection plus independent Q/K/V LoRA deltas."""
    adapter_names = kwargs.pop("adapter_names", None)
    if adapter_names is not None:
        raise ValueError("Independent fused-QKV LoRA does not support mixed batches")
    if layer.merged:
        raise RuntimeError("Independent fused-QKV LoRA does not support merged adapters")

    result, bias = layer.base_layer(x, *args, **kwargs)
    if layer.disable_adapters:
        return result, bias

    active_adapters = list(layer.active_adapters)
    if len(active_adapters) != 1:
        raise NotImplementedError(
            "Independent fused-QKV LoRA supports exactly one active adapter"
        )
    adapter_name = active_adapters[0]
    if adapter_name not in layer.lora_qkv_A:
        raise RuntimeError(
            f"Active adapter {adapter_name!r} has no independent Q/K/V weights"
        )

    result_dtype = result.dtype
    deltas = {}
    for projection in _QKV_PROJECTIONS:
        lora_a = layer.lora_qkv_A[adapter_name][projection]
        lora_b = layer.lora_qkv_B[adapter_name][projection]
        dropped = layer.lora_qkv_dropout[adapter_name][projection](
            x.to(lora_a.weight.dtype)
        )
        deltas[projection] = _linear_tensor(lora_b, _linear_tensor(lora_a, dropped))

    fused_delta = interleave_qkv(
        deltas["q"],
        deltas["k"],
        deltas["v"],
        layer.lora_qkv_num_query_groups,
    )
    result = result + fused_delta * layer.lora_qkv_scaling[adapter_name]

    return result.to(result_dtype), bias
