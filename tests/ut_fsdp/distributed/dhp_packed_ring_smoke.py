"""torchrun on Ascend: compare packed CP1/2/3 outputs and VJPs to individual causal samples."""

import os
from itertools import accumulate
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from mindspeed_mm.fsdp.distributed.context_parallel.dhp_runtime import DHPContext, zigzag_indices
from mindspeed_mm.fsdp.ops.flash_attn.flash_attn import flash_attention_forward, get_attn_mask


def check(context, device, lengths, dim, dtype):
    multiple = 2 * context.size if context.size > 1 else 1
    padded = tuple((n + multiple - 1) // multiple * multiple for n in lengths)
    starts = tuple(accumulate((0, *padded)))
    indices = torch.cat([zigzag_indices(n, context) + start for n, start in zip(padded, starts)])
    torch.manual_seed(12137)
    heads, kv_heads = 4, 2
    full = [torch.randn(1, h, starts[-1], dim).to(dtype) for h in (heads, kv_heads, kv_heads)]
    upstream = torch.randn_like(full[0]).transpose(1, 2).contiguous()
    for i, length in enumerate(lengths):
        upstream[:, starts[i] + length:starts[i + 1]].zero_()
    module = SimpleNamespace(is_causal=True, config=SimpleNamespace(_attn_implementation="flash_attention_2"))

    def evaluate(inputs):
        local = [x.index_select(2, indices).to(device).requires_grad_() for x in inputs]
        out, _ = flash_attention_forward(module, *local, attention_mask=None, ring_in_bnsd=True,
                                         input_layout="BNSD", dhp_context=context,
                                         dhp_segment_lengths=padded if len(lengths) > 1 else None)
        return out, local

    out, local = evaluate(full)
    expected = [x.float().requires_grad_() for x in full]
    reference = []
    for lo, hi in zip(starts, starts[1:]):
        q, k, v = [x[:, :, lo:hi] for x in expected]
        reference.append(F.scaled_dot_product_attention(q, k.repeat_interleave(heads // kv_heads, dim=1),
                        v.repeat_interleave(heads // kv_heads, dim=1), is_causal=True).transpose(1, 2))
    reference = torch.cat(reference, dim=1)
    reference.backward(upstream.float())
    out.backward(upstream.index_select(1, indices).to(device))
    errors = []
    for actual, target in zip([out, *(x.grad for x in local)],
                              [reference.index_select(1, indices), *(x.grad.index_select(2, indices) for x in expected)]):
        a, b = actual.detach().float().cpu(), target.detach().float()
        rel = (a - b).norm() / b.norm()
        errors.append(float(rel))
        assert rel <= torch.finfo(dtype).eps, (context.size, dtype, errors)

    print(f"Validated output and dQ/dK/dV: CP={context.size} lengths={lengths} errors={errors}", flush=True)
    if len(lengths) == 1:
        return
    changed = [x.clone() for x in full]
    for x in changed:
        x[:, :, :padded[0]].add_(2)
    perturbed, local = evaluate(changed)
    second = indices >= padded[0]
    assert torch.equal(out.detach().cpu()[:, second], perturbed.detach().cpu()[:, second])
    perturbed[:, second.to(device)].sum().backward()
    assert all(torch.count_nonzero(x.grad.cpu()[:, :, ~second]) == 0 for x in local)
    print(f"PASS: rank={context.rank} CP={context.size} dtype={dtype} lengths={lengths} padded={padded} "
          f"output/dQ/dK/dV relative errors={errors}; isolated forward/backward", flush=True)


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    try:
        device = torch.device("npu", rank)
        cached = get_attn_mask(device)
        assert get_attn_mask(device, 8).shape == (8, 8)
        assert get_attn_mask(device) is cached
        ranks = tuple(range(dist.get_world_size()))
        for context in (DHPContext(None, (rank,), 0), DHPContext(dist.group.WORLD, ranks, dist.get_rank())):
            check(context, device, (13, 23), 64, torch.float16)
            check(context, device, (1, 37, 145), 128, torch.bfloat16)
            check(context, device, (5, 2051), 64, torch.float16)
            check_recompute(context, device)
            if context.size > 1:
                check(context, device, (1022,), 128, torch.bfloat16)
                check_recompute(context, device, dropout=0.)
    finally:
        dist.destroy_process_group()


def check_recompute(context, device, dropout=0.125):
    lengths = (8 * context.size, 12 * context.size)
    module = SimpleNamespace(is_causal=True, config=SimpleNamespace(_attn_implementation="flash_attention_2"))
    qkv = [torch.randn(1, h, 20, 64, device=device, dtype=torch.float16) for h in (4, 2, 2)]
    def run(q, k, v):
        return flash_attention_forward(module, q, k, v, None, dropout=dropout, ring_in_bnsd=True, input_layout="BNSD",
                                       dhp_context=context, dhp_segment_lengths=lengths)[0]
    rng = torch.npu.get_rng_state(device)
    reference = None
    for recompute in (False, True):
        torch.npu.set_rng_state(rng, device)
        inputs = [x.detach().requires_grad_() for x in qkv]
        out = checkpoint(run, *inputs, use_reentrant=False) if recompute else run(*inputs)
        out.sum().backward()
        tensors = [out.detach(), *(x.grad for x in inputs)]
        if reference is None:
            reference = tensors
        else:
            for name, a, b in zip(("output", "dQ", "dK", "dV"), tensors, reference):
                torch.testing.assert_close(a, b, msg=lambda msg: f"{name} (dropout={dropout}): {msg}")
    print(f"PASS: CP={context.size} dropout replay and non-reentrant checkpoint", flush=True)


if __name__ == "__main__":
    main()
