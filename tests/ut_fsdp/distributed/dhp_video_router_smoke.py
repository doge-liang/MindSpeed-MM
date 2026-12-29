"""Check raw video routing and collective input errors with four Gloo or HCCL workers."""

import argparse
from datetime import timedelta
import os
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import nn

from dhp_accumulation_smoke import training_args
from dhp_cost_fixture import router_config
from mindspeed_mm.fsdp.train import train_engine
from mindspeed_mm.fsdp.train.dhp_text import DHPTextRouter


CONFIG = NS(vision_start_token_id=120, vision_end_token_id=121, image_token_id=122, video_token_id=123,
            vision_config=NS(in_channels=3, temporal_patch_size=2, patch_size=4, spatial_merge_size=2))


def video_pool(device):
    lengths = (10, 25)  # The second input becomes the first (largest) group.
    ids = torch.arange(25).repeat(2, 1)
    ids[0, 1:5] = torch.tensor([120, 123, 123, 121])
    for start in (3, 12):  # Two time slices of the same video.
        ids[1, start:start + 6] = torch.tensor([120, 123, 123, 123, 123, 121])
    mask = torch.arange(25)[None, :] < torch.tensor(lengths)[:, None]
    grid = torch.tensor([[1, 2, 4], [2, 4, 4]])
    patches = torch.arange(40 * 96, dtype=torch.float32).reshape(40, 96).to(torch.bfloat16)
    pool = dict(input_ids=ids, labels=ids.clone(), sample_ids=torch.tensor([10, 11]), attention_mask=mask,
                video_grid_thw=grid, pixel_values_videos=patches)
    return {key: value.to(device) for key, value in pool.items()}


def check_routing(pool):
    router = DHPTextRouter(router_config(2, tokens_per_rank=12), CONFIG)
    routed = router.prepare(pool)
    index = 1 if dist.get_rank() < 3 else 0
    length = (10, 25)[index]
    aligned = (10, 30)[index]
    assert routed.layout == (3, 1) and routed.valid_tokens == 33
    assert routed.context.ranks == ((0, 1, 2) if index else (3,))
    assert routed.pixel_values_videos.device.type == "cpu"
    assert routed.local_labels.device.type == "cpu"
    assert torch.equal(routed.video_grid_thw, pool["video_grid_thw"][index:index + 1].cpu())
    source_row = dist.get_rank() // 2
    assert torch.equal(routed.source_grid, pool["video_grid_thw"][source_row:source_row + 1].cpu())
    assert routed.vision_transfer.source.ranks == ((0, 1) if source_row == 0 else (2, 3))
    patch_slice = slice(8, 40) if source_row else slice(0, 8)
    assert torch.equal(routed.pixel_values_videos, pool["pixel_values_videos"][patch_slice].cpu())
    # A narrow view would keep all 40 patches alive throughout the accumulation window.
    assert routed.pixel_values_videos.untyped_storage().nbytes() == routed.pixel_values_videos.nbytes
    assert torch.equal(routed.input_ids[0, :length], pool["input_ids"][index, :length].cpu())
    assert routed.attention_mask.tolist() == [[True] * length + [False] * (aligned - length)]


def check_uniform_vision_policy(device):
    # A 1x1 spatial plane is valid for merge=1, but cannot supply four
    # nonempty TND segments. T=1 by itself does not force a fallback.
    cfg = NS(vision_start_token_id=120, vision_end_token_id=121, image_token_id=122, video_token_id=123,
             vision_config=NS(in_channels=3, temporal_patch_size=2, patch_size=4, spatial_merge_size=1))
    def make_pool(dimensions):
        widths = [h * w for h, w in dimensions]
        n = max(widths) + 4
        ids = torch.zeros(len(widths), n, dtype=torch.long, device=device)
        mask = torch.zeros_like(ids)
        for i, width in enumerate(widths):
            ids[i, :width + 4] = torch.tensor([20, 120] + [123] * width + [121, 21], device=device)
            mask[i, :width + 4] = 1
        return dict(input_ids=ids, labels=ids.clone(), attention_mask=mask,
                    sample_ids=torch.arange(len(widths), device=device),
                    video_grid_thw=torch.tensor([(1, h, w) for h, w in dimensions], device=device),
                    pixel_values_videos=torch.full((sum(widths), 96), 0.5, device=device))

    def route(dims, p=None):
        opts = router_config(len(dims), tokens_per_rank=16, fixed_vision_cp=p)
        return DHPTextRouter(opts, cfg).prepare(make_pool(dims))

    tiny = route([(1, 1), (2, 2)])
    assert tiny.replicated_vision and tiny.vision_transfer is None  # One small video affects all ranks.
    try:
        route([(1, 1), (2, 2)], 2)
    except ValueError as exc:
        assert "spatial patches for fixed_vision_cp=2" in str(exc), exc
    else:
        raise AssertionError("An explicit infeasible fixed vision CP must be rejected")
    nondivisible = route([(2, 2)] * 3)
    assert nondivisible.replicated_vision and nondivisible.vision_transfer is None
    enough = route([(2, 2)])
    assert not enough.replicated_vision and enough.vision_transfer.source.size == 4
    forced_cp1 = route([(2, 2)], p=1)
    assert forced_cp1.replicated_vision and forced_cp1.vision_transfer is None


def check_rejected_updates(pool):
    # A partial update must never reach the model or optimizer, even when only one
    # rank sees an invalid or different second microbatch.
    args = training_args(2, 2, 1)
    args.training.global_batch_size = 4
    args.features.dhp.tokens_per_rank = 12
    ps = NS(fully_shard_parallel_size=4, tensor_parallel_size=1, expert_parallel_size=1,
            is_cp_enable=lambda: False, get_dp_group_size=lambda: 4)
    model = nn.Linear(1, 1)
    model.config = CONFIG
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    initial = model.weight.detach().clone()
    for case, expected in [("truncated", "patch count"), ("misplaced", "placeholders"),
                           ("changed", "same DHP logical batch")]:
        bad = dict(pool)
        if dist.get_rank() == 1:
            if case == "truncated":
                bad["pixel_values_videos"] = pool["pixel_values_videos"][:-1]
            elif case == "misplaced":
                bad["input_ids"] = pool["input_ids"].clone()
                bad["input_ids"][1, 4] = 1
            else:
                bad["pixel_values_videos"] = pool["pixel_values_videos"].clone()
                bad["pixel_values_videos"][0, 0] = -1.
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
        with patch.object(train_engine, "get_parallel_state", return_value=ps), \
             patch.object(train_engine, "get_time", return_value=0.), \
             patch.object(train_engine, "prime_cpu_affinity_binding"), \
             patch.object(model, "forward", side_effect=AssertionError("unexpected forward")) as forward, \
             patch.object(optimizer, "step", side_effect=AssertionError("unexpected optimizer update")) as step:
            engine = train_engine.TrainEngine(args, [pool, bad], model, optimizer, scheduler, checkpointer=object())
            try:
                engine.train()
            except ValueError as exc:
                assert expected in str(exc), exc
            else:
                raise AssertionError(f"rank {dist.get_rank()} accepted {case}")
            forward.assert_not_called()
            step.assert_not_called()
            assert engine.iteration == engine.consumed_train_samples == engine.dhp_router._prepared_steps == 0
            assert model.weight.grad is None and torch.equal(initial, model.weight.detach())


def check_lazy_loader_and_dynamic_m(device):
    # 1. Verify rank-local video_pixel_loader matches eager routing bit-for-bit
    #    and never reads videos owned by other ranks.
    pool = video_pool(device)
    eager = DHPTextRouter(router_config(2, tokens_per_rank=12), CONFIG).prepare(pool)
    offsets = (0, 8, 40)
    patches_cpu = pool["pixel_values_videos"].detach().cpu()
    requested = []

    def loader(indices):
        requested.append(indices)
        return torch.cat([patches_cpu[offsets[i]:offsets[i + 1]] for i in indices], dim=0)

    lazy_pool = {k: v for k, v in pool.items() if k != "pixel_values_videos"}
    lazy_pool["video_pixel_loader"] = loader
    lazy_pool["video_pixel_digests"] = ("vid0-sha", "vid1-sha")
    lazy = DHPTextRouter(router_config(2, tokens_per_rank=12), CONFIG).prepare(lazy_pool)
    assert requested == [(dist.get_rank() // 2,)], f"Unexpected lazy reads: {requested}"
    assert torch.equal(lazy.pixel_values_videos, eager.pixel_values_videos)
    assert torch.equal(lazy.input_ids, eager.input_ids)
    assert torch.equal(lazy.local_labels, eager.local_labels)
    assert lazy.layout == eager.layout and lazy.valid_tokens == eager.valid_tokens

    # 2. Verify Paper Fig. 3 dynamic M + ShardedVisionOwners + lazy rank-local loader:
    #    6 videos of length 10 with T=12 on 4 ranks -> 6 BFD bins -> M=2 balanced [3, 3] microbatches!
    ids = torch.arange(10).repeat(6, 1)
    for i in range(6):
        ids[i, 1:5] = torch.tensor([120, 123, 123, 121])
        ids[i, 0] = 10 + i
    labels = ids.clone()
    mask = torch.ones_like(ids)
    grid = torch.tensor([[1, 2, 4]] * 6)
    per_video = [torch.full((8, 96), float(i + 1), dtype=torch.bfloat16) for i in range(6)]
    dyn_reads = []

    def dyn_loader(indices):
        dyn_reads.append(indices)
        return torch.cat([per_video[i] for i in indices], dim=0)

    dyn_batch = dict(
        input_ids=ids.to(device), labels=labels.to(device), attention_mask=mask.to(device),
        sample_ids=torch.arange(6, device=device), video_grid_thw=grid.to(device),
        video_pixel_loader=dyn_loader, video_pixel_digests=tuple(f"v{i}" for i in range(6)),
    )
    opts = router_config(6, tokens_per_rank=12, sequence_packing=True, dynamic_microbatches=True,
                         packed_vision_owners=True)
    router = DHPTextRouter(opts, CONFIG)
    batches = router.prepare_step(lambda: dyn_batch, 1)
    assert len(batches) == 2, f"Expected M=2 balanced microbatches, got {len(batches)}"
    assert [len(b.layout) for b in batches] == [3, 3], [b.layout for b in batches]
    assert sum(b.valid_tokens for b in batches) == 6 * 9
    # Each microbatch has 3 videos across 4 ranks, so each rank reads at most 1 video per microbatch (<=2 total, not 6!).
    assert all(len(r) == 1 for r in dyn_reads) and len(dyn_reads) == 2, dyn_reads
    for mb, reads in zip(batches, dyn_reads, strict=True):
        assert torch.equal(mb.pixel_values_videos, per_video[reads[0]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "npu"), default="cpu")
    args = parser.parse_args()
    device = torch.device("cpu")
    if args.device == "npu":
        import torch_npu
        device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
        torch.npu.set_device(device)
    torch.set_num_threads(1)
    dist.init_process_group("hccl" if args.device == "npu" else "gloo", timeout=timedelta(minutes=2))
    try:
        if dist.get_world_size() != 4:
            raise ValueError("Launch with four workers")
        pool = video_pool(device)
        check_routing(pool)
        check_uniform_vision_policy(device)
        check_rejected_updates(pool)
        check_lazy_loader_and_dynamic_m(device)
        if dist.get_rank() == 0:
            print(f"PASS: four ranks, {device.type} video inputs, sorted patch ownership, lazy rank-local loader, "
                  "dynamic M microbatches, and collective rejection of invalid windows",
                  flush=True)
    finally:
        dist.destroy_process_group()
