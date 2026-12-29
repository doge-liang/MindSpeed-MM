"""Verify visual producer assignment and the inverse transfer on four real ranks."""
import argparse
import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from mindspeed_mm.fsdp.distributed.context_parallel.dhp_planner import aligned_ring_length
from mindspeed_mm.fsdp.distributed.context_parallel.dhp_runtime import DHPContext, zigzag_indices
from mindspeed_mm.fsdp.distributed.context_parallel.dhp_vision_shards import ShardedVisionOwners


def check(rank, device, long_positions):
    groups = [SimpleNamespace(cp_size=2, sample_indices=(2,)), SimpleNamespace(cp_size=1, sample_indices=(3, 0)),
              SimpleNamespace(cp_size=1, sample_indices=(1,))]
    lengths = (12, 8, 21, 10)
    positions = ([2, 5, 6], [3, 6], long_positions, [1, 3, 6])
    ids = torch.zeros((4, max(lengths)), dtype=torch.long)
    for i, places in enumerate(positions):
        ids[i, places] = 1
    plan = ShardedVisionOwners.from_plan(groups, rank, lengths, [4 * len(p) for p in positions], 2, ids, 1)
    source, = plan.source_samples
    n = len(positions[source])
    rows = torch.arange(n, device=device, dtype=torch.float32).view(n, 1, 1)
    levels = torch.arange(4, device=device, dtype=torch.float32).view(1, 4, 1)
    x = (rows + 1 + 10 * source + 100 * levels).requires_grad_()
    main, deep = plan.encode(lambda p, _: ((p[:, 0],), list(p[:, 1:].unbind(1))), x, None, None)
    y = torch.stack((torch.cat(main), *deep), dim=1)
    expected = []
    gradients = {}
    start = 0
    for group in groups:
        for lane in range(group.cp_size):
            ctx = DHPContext(None, tuple(range(start, start + group.cp_size)), lane)
            for sample in group.sample_indices:
                owned = set(zigzag_indices(aligned_ring_length(lengths[sample], ctx.size), ctx).tolist())
                for row, pos in enumerate(positions[sample]):
                    if start + lane == rank:
                        expected.append([1 + 10 * sample + row + 100 * i if pos in owned else 0 for i in range(4)])
                    if sample == source and pos in owned:
                        gradients[row] = start + lane + 1
        start += group.cp_size
    torch.testing.assert_close(y.squeeze(-1), torch.tensor(expected, device=device, dtype=x.dtype))
    (y * (rank + 1)).sum().backward()
    dx = torch.tensor([gradients[i] for i in range(n)], device=device, dtype=x.dtype).view(-1, 1, 1)
    torch.testing.assert_close(x.grad, dx.expand_as(x))


def check_waves(rank, device, layout, row_counts):
    groups = [SimpleNamespace(cp_size=degree, sample_indices=samples) for degree, samples in layout]
    n = len(row_counts)
    lengths = (24,) * n
    positions = [tuple(range(1, 1 + count)) for count in row_counts]
    ids = torch.zeros((n, 24), dtype=torch.long)
    for sample, places in enumerate(positions):
        ids[sample, list(places)] = 1
    plans = [ShardedVisionOwners.from_plan(groups, r, lengths, [4 * c for c in row_counts], 2, ids, 1)
             for r in range(4)]
    plan = plans[rank]
    waves = (n + 3) // 4
    real_sources = [
        tuple(owner.source_samples[i] for i, real in zip(owner.round_sources, owner.round_real, strict=True) if real)
        for owner in plans
    ]
    assert sorted(s for sources in real_sources for s in sources) == list(range(n))
    assert sum(not real for owner in plans for real in owner.round_real) == waves * 4 - n
    assert all(len(owner.round_sources) == len(owner.round_real) == waves for owner in plans)
    for owner, real in zip(plans, real_sources, strict=True):
        if real:
            assert owner.source_samples == real
            assert all(owner.source_samples[i] == min(real, key=row_counts.__getitem__)
                       for i, flag in zip(owner.round_sources, owner.round_real, strict=True) if not flag)

    target_samples = [samples for degree, samples in layout for _ in range(degree)]

    def row_ids(samples):
        return [(s, i) for s in samples for i in range(row_counts[s])]

    def wire_rows(rows, spans):
        return [rows[i] for a, b in spans for i in range(a, b)]

    for producer, owner in enumerate(plans):
        produced_rows = row_ids(real_sources[producer])
        sent = []
        for consumer, spans in enumerate(owner.send):
            wire = wire_rows(produced_rows, spans)
            sent.extend(wire)
            assert wire == wire_rows(row_ids(target_samples[consumer]), plans[consumer].receive[producer])
        assert sorted(sent) == sorted(produced_rows)
    if n == 9:
        # Peer 1 sends sample 7 before 2 to peer 2, whose language order is the reverse.
        assert real_sources[1][:2] == (7, 2)
        assert plans[2].receive[1][0][0] > plans[2].receive[1][1][0]

    consumers = {}
    start = 0
    for degree, samples in layout:
        for lane in range(degree):
            ctx = DHPContext(None, tuple(range(start, start + degree)), lane)
            owned = set(zigzag_indices(aligned_ring_length(24, degree), ctx).tolist())
            for sample in samples:
                for row, pos in enumerate(positions[sample]):
                    if pos in owned:
                        assert (sample, row) not in consumers
                        consumers[sample, row] = start + lane
        start += degree

    staged = row_ids(plan.source_samples)
    levels = torch.arange(4, device=device, dtype=torch.float32).view(1, 4, 1)
    pixels = torch.tensor([1 + 10 * s + i for s, i in staged], device=device, dtype=torch.float32)
    pixels = (pixels.view(-1, 1, 1) + 100 * levels).repeat_interleave(4, dim=0).requires_grad_()
    grid = torch.tensor([(row_counts[s], 2, 2) for s in plan.source_samples], device=device)
    activations = []

    def encode_video(p, g):
        assert g.shape == (1, 3) and g.prod().item() == p.size(0)
        features = p[::4].clone()
        features.retain_grad()
        activations.append(features)
        return (features[:, 0],), list(features[:, 1:].unbind(1))

    with patch.object(dist, "all_to_all_single", wraps=dist.all_to_all_single) as exchange:
        main, deep = plan.encode(encode_video, pixels, grid, None)
        y = torch.stack((torch.cat(main), *deep), dim=1)
        assert exchange.call_count == 1
        expected = [[1 + 10 * s + i + 100 * j if consumers[s, i] == rank else 0 for j in range(4)]
                    for s, i in row_ids(target_samples[rank])]
        torch.testing.assert_close(y.squeeze(-1), y.new_tensor(expected), rtol=0, atol=0)
        (y * (rank + 1)).sum().backward()
        assert exchange.call_count == 2
    for src, real, features in zip(plan.round_sources, plan.round_real, activations, strict=True):
        sample = plan.source_samples[src]
        expected = [consumers[sample, i] + 1 if real else 0 for i in range(row_counts[sample])]
        grad = features.new_tensor(expected).view(-1, 1, 1).expand_as(features)
        torch.testing.assert_close(features.grad, grad, rtol=0, atol=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "npu"), default="cpu")
    backend = parser.parse_args().device
    rank = int(os.environ["LOCAL_RANK"])
    if backend == "npu":
        import torch_npu
        torch.npu.set_device(rank)
    device = torch.device("cpu") if backend == "cpu" else torch.device("npu", rank)
    dist.init_process_group("hccl" if backend == "npu" else "gloo")
    try:
        assert dist.get_world_size() == 4
        check(rank, device, [1, 3, 4, 6, 12, 15, 16, 17, 19])
        check(rank, device, [7, 8, 9])  # One CP lane has no local visual row.
        check_waves(rank, device, [(2, (0,)), (1, (1, 2)), (1, (3, 4))], (5, 4, 6, 2, 3))
        check_waves(rank, device, [(3, (1, 0)), (1, (2,))], (3, 5, 2))
        check_waves(rank, device, [(2, (0,)), (1, (1, 2, 3, 4, 5, 6, 7)), (1, (8,))],
                    (8, 7, 3, 3, 3, 2, 2, 6, 8))
        dist.barrier()
        if rank == 0:
            print("DHP_VISUAL_SHARDS_PASS", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
