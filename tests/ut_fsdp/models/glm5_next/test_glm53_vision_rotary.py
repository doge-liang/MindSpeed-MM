# Copyright 2026 Huawei Technologies Co., Ltd.
"""Vision rotary forward/backward checks, including the original CPU fallback."""
import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

try:
    import torch_npu
except ImportError:
    torch_npu = None


def load_rotary(npu_module, arch35=False):
    path = (Path(__file__).resolve().parents[4]
            / "mindspeed_mm/fsdp/models/glm5_next/modeling_glm5_next.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name in {"rotate_half", "apply_rotary_pos_emb_vision"}]
    namespace = dict(torch=torch, torch_npu=npu_module, IS_NPU_AVAILABLE=True,
                     is_arch35=lambda: arch35)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["apply_rotary_pos_emb_vision"]


def reference(q, k, cos, sin):
    def rotate(x):
        left, right = x.chunk(2, dim=-1)
        return torch.cat((-right, left), dim=-1)

    result = []
    for x in (q, k):
        # Match the original shared FP32 cast, including its backward rounding.
        fp32 = x.float()
        result.append((fp32 * cos.unsqueeze(-2).float()
                       + rotate(fp32) * sin.unsqueeze(-2).float()).to(x.dtype))
    return tuple(result)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("arch35", [False, True])
def test_cpu_fallback_forward_backward_when_npu_is_installed(dtype, arch35):
    def unexpected_npu_call(*args):
        raise AssertionError("CPU tensors must not call an NPU operator")

    function = load_rotary(SimpleNamespace(npu_rotary_mul=unexpected_npu_call), arch35)
    torch.manual_seed(42)
    q = torch.randn(17, 4, 64, dtype=dtype, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    angle = torch.randn(17, 32).repeat(1, 2)
    cos, sin = angle.cos(), angle.sin()
    outputs = function(q, k, cos, sin, use_fused=True)
    expected = reference(q, k, cos, sin)
    gradients = tuple(torch.randn_like(x) for x in outputs)
    actual_grads = torch.autograd.grad(outputs, (q, k), gradients)
    expected_grads = torch.autograd.grad(expected, (q, k), gradients)
    for actual, target in zip(outputs + actual_grads, expected + expected_grads):
        torch.testing.assert_close(actual, target, rtol=0, atol=0)


@pytest.mark.parametrize("arch35", [False, True])
@pytest.mark.parametrize("rotary_dtype", [torch.float32, torch.bfloat16])
def test_supported_npu_inputs_use_the_same_rotary_calls_on_a3_and_a5(arch35, rotary_dtype):
    # Routing test only: real NPU arithmetic is covered by the hardware test below.
    device = SimpleNamespace(type="npu")
    q = SimpleNamespace(device=device, dtype=torch.bfloat16, ndim=3, shape=(257, 16, 64))
    k = SimpleNamespace(device=device, dtype=torch.bfloat16, ndim=3, shape=q.shape)
    cos = Mock(device=device, dtype=rotary_dtype, shape=(257, 64))
    sin = Mock(device=device, dtype=rotary_dtype, shape=(257, 64))
    operator = Mock(side_effect=["q_embed", "k_embed"])
    function = load_rotary(SimpleNamespace(npu_rotary_mul=operator), arch35)
    assert function(q, k, cos, sin, use_fused=True) == ("q_embed", "k_embed")
    cos.unsqueeze.assert_called_once_with(-2)
    sin.unsqueeze.assert_called_once_with(-2)
    rotary_cos = cos.unsqueeze.return_value.contiguous.return_value
    rotary_sin = sin.unsqueeze.return_value.contiguous.return_value
    assert [call.args for call in operator.call_args_list] == [
        (q, rotary_cos, rotary_sin), (k, rotary_cos, rotary_sin),
    ]


@pytest.mark.parametrize("arch35", [False, True])
@pytest.mark.parametrize("rotary_dtypes", [
    (torch.float32, torch.float32), (torch.bfloat16, torch.bfloat16),
])
@pytest.mark.parametrize("use_fused,head_dim,dtype", [
    (False, 64, torch.bfloat16),
    (True, 32, torch.bfloat16),
    (True, 64, torch.float32),
])
def test_disabled_or_unsupported_npu_inputs_keep_original_fallback(arch35, use_fused, head_dim, dtype, rotary_dtypes):
    # Present NPU metadata but use CPU tensors for the fallback arithmetic.
    # Enabling support for Atlas A3 training products must not weaken dtype/layout checks
    # or accidentally enable fusion in an existing default configuration.
    torch.manual_seed(42)
    q = torch.randn(17, 4, head_dim, dtype=dtype, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    angle = torch.randn(17, head_dim // 2).repeat(1, 2)
    cos, sin = angle.cos().to(rotary_dtypes[0]), angle.sin().to(rotary_dtypes[1])
    device = SimpleNamespace(type="npu")

    def proxy(tensor):
        return SimpleNamespace(device=device, dtype=tensor.dtype, ndim=tensor.ndim,
                               shape=tensor.shape, float=tensor.float, unsqueeze=tensor.unsqueeze)

    operator = Mock(side_effect=AssertionError("fallback must not call RotaryMul"))
    function = load_rotary(SimpleNamespace(npu_rotary_mul=operator), arch35)
    actual = function(*(proxy(tensor) for tensor in (q, k, cos, sin)), use_fused=use_fused)
    expected = reference(q, k, cos, sin)
    gradients = tuple(torch.randn_like(x) for x in actual)
    actual_grads = torch.autograd.grad(actual, (q, k), gradients)
    expected_grads = torch.autograd.grad(expected, (q, k), gradients)
    for value, target in zip(actual + actual_grads, expected + expected_grads):
        torch.testing.assert_close(value, target, rtol=0, atol=0)
    operator.assert_not_called()


@pytest.mark.skipif(torch_npu is None or not torch.npu.is_available(), reason="requires an available NPU")
@pytest.mark.parametrize("tokens", [257, 8192])
@pytest.mark.parametrize("rotary_dtype", [torch.float32, torch.bfloat16])
def test_npu_bf16_matches_frozen_fusion_and_fp32_reference(tokens, rotary_dtype):
    from mindspeed_mm.fsdp.utils.device import is_arch35

    operator = Mock(wraps=torch_npu.npu_rotary_mul)
    function = load_rotary(SimpleNamespace(npu_rotary_mul=operator), arch35=is_arch35())
    torch.manual_seed(42)
    q = torch.randn(tokens, 16, 64, device="npu", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    angle = torch.randn(tokens, 32, device="npu").repeat(1, 2)
    cos, sin = angle.cos().to(rotary_dtype), angle.sin().to(rotary_dtype)
    outputs = function(q, k, cos, sin, use_fused=True)
    assert operator.call_count == 2
    frozen = tuple(torch_npu.npu_rotary_mul(x, cos.unsqueeze(-2).contiguous(),
                                           sin.unsqueeze(-2).contiguous()) for x in (q, k))
    expected = reference(q, k, cos, sin)
    gradients = tuple(torch.randn_like(x) for x in outputs)
    actual_grads = torch.autograd.grad(outputs, (q, k), gradients)
    frozen_grads = torch.autograd.grad(frozen, (q, k), gradients)
    expected_grads = torch.autograd.grad(expected, (q, k), gradients)
    for actual, target in zip(outputs + actual_grads, frozen + frozen_grads):
        torch.testing.assert_close(actual, target, rtol=0, atol=0)
    for actual, target in zip(outputs + actual_grads, expected + expected_grads):
        torch.testing.assert_close(actual, target, rtol=0.02, atol=0.02)


@pytest.mark.parametrize("rotary_dtypes", [
    (torch.float16, torch.float16), (torch.float64, torch.float64),
    (torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16),
])
def test_unsupported_rotary_dtypes_keep_eager_fallback(rotary_dtypes):
    # Reuse the same forward/backward reference with otherwise supported inputs.
    test_disabled_or_unsupported_npu_inputs_keep_original_fallback(
        True, True, 64, torch.bfloat16, rotary_dtypes)
