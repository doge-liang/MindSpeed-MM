"""Check packed visual rows and cotangents across four Gloo or HCCL ranks."""

import argparse
from datetime import timedelta
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist

from mindspeed_mm.fsdp.distributed.context_parallel.dhp_runtime import DHPGroupRegistry
from mindspeed_mm.fsdp.distributed.context_parallel.fixed_vision import VisionTransfer, transfer_vision_levels


def check(registry, source_degree, groups, device):
    world, rank = dist.get_world_size(), dist.get_rank()
    source = registry.for_layout((source_degree,) * (world // source_degree), allow_create=True)
    target = registry.for_layout(tuple(g.cp_size for g in groups), allow_create=True)
    count = world // source_degree
    source_id = rank // source_degree
    leader = 0
    for group in groups:
        if leader == target.ranks[0]:
            sample_ids = group.sample_indices
            break
        leader += group.cp_size
    rows = tuple(range(2, 2 + count))
    plan = VisionTransfer.from_plan(source, target, groups, rows, source_id, sample_ids)
    full = [torch.arange(n * 2, device=device).reshape(n, 2).float() + 10 * j for j, n in enumerate(rows)]
    x = full[source_id].clone().requires_grad_()
    y = (full[source_id] + 1).requires_grad_()
    (main,), (deep,) = transfer_vision_levels(plan, x, [y])
    expected = torch.cat([full[j] for j in sample_ids])
    torch.testing.assert_close(main, expected)
    torch.testing.assert_close(deep, expected + 1)
    # Row-specific multipliers catch an exchange that swaps videos only on backward.
    ((rank + 1) * (main * expected + deep * (expected + 1))).sum().backward()
    first = 0
    for group in groups:
        if source_id in group.sample_indices:
            grad_scale = sum(range(first + 1, first + group.cp_size + 1)) / source_degree
            break
        first += group.cp_size
    torch.testing.assert_close(x.grad, full[source_id] * grad_scale)
    torch.testing.assert_close(y.grad, (full[source_id] + 1) * grad_scale)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "npu"), default="cpu")
    args = parser.parse_args()
    device = torch.device("cpu")
    if args.device == "npu":
        import torch_npu  # noqa: F401 - register the HCCL backend
        device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
        torch.npu.set_device(device)
    dist.init_process_group("gloo" if args.device == "cpu" else "hccl", timeout=timedelta(minutes=2))
    try:
        assert dist.get_world_size() == 4
        registry = DHPGroupRegistry()
        G = SimpleNamespace
        check(registry, 2, [G(sample_indices=(1, 0), cp_size=4)], device)
        check(registry, 1, [G(sample_indices=(3, 0), cp_size=1), G(sample_indices=(2, 1), cp_size=3)], device)
        if dist.get_rank() == 0:
            print("PASS: packed visual features, DeepStack rows and reverse cotangents")
    finally:
        dist.destroy_process_group()
