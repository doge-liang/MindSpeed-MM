"""Run a packed Qwen3-VL FSDP update against independent, single-video forwards."""

from copy import deepcopy
from datetime import timedelta
from itertools import accumulate
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.nn import functional as F

from dhp_accumulation_smoke import training_args
from dhp_fsdp2_smoke import GlooGatherKV, IGNORE_INDEX, LEARNING_RATE
from dhp_qwen_video_gloo import gloo_frame_attention
from test_qwen_dhp_video import tiny_config
from mindspeed_mm.fsdp.distributed.context_parallel.dhp_runtime import DHPContext, zigzag_indices
from mindspeed_mm.fsdp.distributed.context_parallel.dhp_vision_shards import ShardedVisionOwners
from mindspeed_mm.fsdp.models.qwen3vl import modeling_qwen3_vl as qwen
from mindspeed_mm.fsdp.train import train_engine


def local_positions(widths, ctx, device):
    starts = list(accumulate((0, *widths)))
    return torch.cat([zigzag_indices(width, ctx, device) + start for width, start in zip(widths, starts)])


def packed_gloo_attention(module, query, key, value, attention_mask, scaling, dhp_context,
                          dhp_segment_lengths=None, **kwargs):
    """Test backend: gather K/V on the actual group, then apply a block-causal mask."""
    ctx = dhp_context
    widths = dhp_segment_lengths or (query.shape[2] * ctx.size,)
    device = query.device
    position = local_positions(widths, ctx, device)
    if ctx.size > 1:
        kv = torch.stack([t[0].transpose(0, 1) for t in (key, value)])
        gathered = GlooGatherKV.apply(kv, ctx)
        order = torch.cat([local_positions(widths, DHPContext(ctx.group, ctx.ranks, r), device)
                           for r in range(ctx.size)])
        full = torch.cat(gathered.unbind(0), dim=1).index_select(1, order.argsort())
        key, value = (t.transpose(0, 1).unsqueeze(0) for t in full)
    ends = torch.tensor(list(accumulate(widths)), device=device)
    columns = torch.arange(sum(widths), device=device)
    segments = torch.bucketize(columns, ends, right=True)
    visible = (segments[position, None] == segments[None, :]) & (columns[None, :] <= position[:, None])
    mask = query.new_zeros(visible.shape).masked_fill_(~visible, torch.finfo(query.dtype).min)
    return qwen.eager_attention_forward(module, query, key, value, mask[None, None], scaling=scaling)


def video_pool(lengths, index):
    # Each real pixel tensor and placeholder grid follows tiny_config's 2x2 spatial merger.
    n = max(lengths)
    ids = torch.zeros(len(lengths), n, dtype=torch.long)
    labels = torch.full_like(ids, IGNORE_INDEX)
    grids, pixels = [], []
    for row, length in enumerate(lengths):
        # Odd/even rows have different frame counts when the sequence fits two frames.
        frames = 2 if length >= 12 and (row + index) % 2 else 1
        grids.append((frames, 2, 2))
        pixels.append(torch.randn(frames * 4, 96))
        ids[row, :length] = (torch.arange(length) + 11 * row + 7 * index) % 100
        for frame in range(frames):
            start = 1 + 3 * frame
            ids[row, start:start+3] = torch.tensor([120, 123, 121])
        labels[row, 0] = 7  # A real target at position zero must never be predicted across a boundary.
        count = min(row + 1, length - 3 * frames - 1)
        labels[row, length-count:length] = ids[row, length-count:length]
    return dict(input_ids=ids, labels=labels,
                attention_mask=(torch.arange(n)[None, :] < torch.tensor(lengths)[:, None]).long(),
                sample_ids=torch.arange(len(lengths)) + index * len(lengths), video_grid_thw=torch.tensor(grids),
                pixel_values_videos=torch.cat(pixels))


def dense_video_losses(model, pool, lengths):
    pixels = pool["pixel_values_videos"].split(pool["video_grid_thw"].prod(dim=1).tolist())
    outputs, losses = [], []
    for row, length in enumerate(lengths):
        logits = model(input_ids=pool["input_ids"][row:row+1, :length],
                       attention_mask=pool["attention_mask"][row:row+1, :length],
                       pixel_values_videos=pixels[row], video_grid_thw=pool["video_grid_thw"][row:row+1],
                       use_cache=False).logits[0]
        outputs.append(logits.detach().clone())
        losses.append(F.cross_entropy(logits[:-1], pool["labels"][row, 1:length], reduction="sum"))
    return outputs, losses


def run(lengths, vision_cp, expected_groups, *, owners=False, sparse=False, residency="none", tokens_per_rank=16):
    # Import after MindSpeed-MM has installed its FSDP2 adapter.
    from torch.distributed.fsdp import fully_shard

    torch.manual_seed(2026)
    model = qwen.Qwen3VLForConditionalGeneration(tiny_config()).train().float()
    reference = deepcopy(model)
    pools = [video_pool(lengths, i) for i in range(2)]
    if sparse:
        # Rank zero still visits lm_head when none of its packed tokens are supervised.
        pools[0]["labels"][:2].fill_(IGNORE_INDEX)
    total_targets = sum((pool["labels"][:, 1:] != IGNORE_INDEX).sum().item() for pool in pools)
    args = training_args(len(pools), len(lengths), 1)
    args.training.global_batch_size = len(pools) * len(lengths)
    args.features.dhp.tokens_per_rank = tokens_per_rank
    args.features.dhp.sequence_packing = True
    args.features.dhp.packed_vision_owners = owners
    args.features.dhp.fixed_vision_cp = vision_cp
    args.features.dhp.sparse_lm_head = sparse
    args.features.dhp.weight_residency = residency
    ps = SimpleNamespace(fully_shard_parallel_size=4, tensor_parallel_size=1, expert_parallel_size=1,
                         is_cp_enable=lambda: False, is_ulysses_enable=lambda: False, get_dp_group_size=lambda: 4)
    mesh = init_device_mesh("cpu", (4,))
    for module in [*model.model.visual.blocks, *model.model.visual.deepstack_merger_list, model.model.visual.merger,
                   model.model.visual, model.model.language_model.embed_tokens, *model.model.language_model.layers,
                   model.model.language_model, model.lm_head, model]:
        fully_shard(module, mesh=mesh)
    model.model.language_model.config._attn_implementation = "flash_attention_2"
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, foreach=False)
    ref_optimizer = torch.optim.SGD(reference.parameters(), lr=LEARNING_RATE, foreach=False)
    prepared, actual_logits, dense_logits, dense_ce = [], [], [], []
    vit_calls = []
    sharded_vision = owners and vision_cp == 1 and any(len(ranks) > 1 for ranks, _ in expected_groups)

    def record_grid(_module, _args, kwargs):
        vit_calls.append(kwargs["grid_thw"].shape[0])

    def collect_logits(_module, _args, kwargs, result):
        logits = result.logits.detach().clone()[0]
        if sparse:
            labels = prepared[len(actual_logits)].local_labels.flatten()
            valid = (labels != IGNORE_INDEX).nonzero().flatten()
            kept = kwargs["logits_to_keep"]
            torch.testing.assert_close(kept, valid if valid.numel() else torch.zeros(1, dtype=torch.long))
            logits = logits.new_zeros((labels.numel(), logits.size(-1))).index_copy_(0, kept, logits)
        actual_logits.append(logits)

    with patch.object(qwen, "get_parallel_state", return_value=ps), \
         patch.object(train_engine, "get_parallel_state", return_value=ps), \
         patch.object(train_engine, "move_to_device", side_effect=lambda b, dtype: b), \
         patch.object(qwen, "_spatial_video_attention", gloo_frame_attention), \
         patch.object(qwen, "ALL_ATTENTION_FUNCTIONS", {"flash_attention_2": packed_gloo_attention}):
        for pool in pools:
            logits, losses = dense_video_losses(reference, pool, lengths)
            dense_logits.append(logits)
            dense_ce.append(torch.stack([loss.detach() for loss in losses]))
            (sum(losses) / total_targets).backward()
        engine = train_engine.TrainEngine(args, pools, model, optimizer, None, checkpointer=object())
        route = engine.dhp_router.prepare_step
        def capture(*args, **kwargs):
            result = route(*args, **kwargs)
            prepared.extend(result)
            return result
        handle = model.register_forward_hook(collect_logits, with_kwargs=True)
        vit_handle = model.model.visual.register_forward_pre_hook(record_grid, with_kwargs=True)
        try:
            with patch.object(engine.dhp_router, "prepare_step", side_effect=capture), \
                 patch.object(model.model, "get_rope_index", side_effect=AssertionError("Expected cached mRoPE")):
                metrics = engine.train_step(iter(pools))
        finally:
            handle.remove()
            vit_handle.remove()
    assert len(actual_logits) == len(prepared) == len(pools)
    if sharded_vision:
        rounds = (len(lengths) + dist.get_world_size() - 1) // dist.get_world_size()
        assert vit_calls == [1] * (rounds * len(pools))
        for batch in prepared:
            assert isinstance(batch.vision_owners, ShardedVisionOwners)
            assert len(batch.vision_owners.round_sources) == rounds
    elif owners and vision_cp == 1:
        assert vit_calls == [len(batch.sample_indices) for batch in prepared]
        assert all(batch.vision_owners is None and batch.replicated_vision for batch in prepared)
    seen = [None] * 4
    align = dict(rtol=3e-4, atol=3e-5)  # Same FP32 reference tolerance as dhp_qwen_video_gloo.py.
    for micro, (batch, logits) in enumerate(zip(prepared, actual_logits)):
        ctx = batch.context
        members = tuple(batch.sample_indices)
        if batch.vision_owners is not None:
            owner = batch.vision_owners
            full_grid = pools[micro]["video_grid_thw"]
            all_patches = pools[micro]["pixel_values_videos"].split(full_grid.prod(1).tolist())
            assert owner.source_samples == tuple(dict.fromkeys(owner.source_samples))
            torch.testing.assert_close(batch.source_grid, full_grid[list(owner.source_samples)])
            torch.testing.assert_close(batch.pixel_values_videos, torch.cat([all_patches[i] for i in owner.source_samples]))
        dist.all_gather_object(seen, (ctx.ranks, members))
        assert sorted(set(seen)) == expected_groups, seen
        widths = batch.segment_lengths or (logits.shape[0] * ctx.size,)
        assert len(widths) == len(members)
        positions = local_positions(widths, ctx, logits.device)
        per_row = logits.new_zeros(len(lengths))
        start = 0
        for width, row in zip(widths, members):
            loc = (positions >= start) & (positions < start + lengths[row])
            if sparse:
                loc &= batch.local_labels.flatten() != IGNORE_INDEX
            within = positions[loc] - start
            torch.testing.assert_close(logits[loc], dense_logits[micro][row][within], **align)
            expected_labels = torch.full((width,), IGNORE_INDEX, dtype=torch.long)
            expected_labels[:lengths[row]-1] = pools[micro]["labels"][row, 1:lengths[row]]
            seg = (positions >= start) & (positions < start + width)
            labels = batch.local_labels.flatten()[seg]
            torch.testing.assert_close(labels, expected_labels[positions[seg] - start])
            per_row[row] = F.cross_entropy(logits[seg], labels, reduction="sum")
            start += width
        dist.all_reduce(per_row)
        torch.testing.assert_close(per_row, dense_ce[micro], **align)
    torch.testing.assert_close(torch.tensor(metrics["loss"]), sum(x.sum() for x in dense_ce) / total_targets, **align)
    expected = dict(reference.named_parameters())
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad.full_tensor(), expected[name].grad, **align)
    optimizer.step()
    ref_optimizer.step()
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.full_tensor(), expected[name], rtol=0, atol=3e-5 * LEARNING_RATE)
    if dist.get_rank() == 0:
        print(f"PASS packed FSDP Qwen video: lengths={lengths} vision_cp={vision_cp} groups={expected_groups} "
              f"GA=2 targets={total_targets}; per-video logits, loss sums, all gradients and updates", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=timedelta(minutes=2))
    try:
        assert dist.get_world_size() == 4
        run((8, 22, 12), 1, [((0, 1, 2), (1, 0)), ((3,), (2,))])
        run((11, 9, 7, 5), 1, [((0, 1), (0, 3)), ((2, 3), (1, 2))])
        run((7, 9), 2, [((0, 1, 2, 3), (1, 0))])
        run((8, 22, 12), 1, [((0, 1, 2), (1, 0)), ((3,), (2,))], owners=True)
        # Five videos across four ranks leave three filler slots in wave two.
        run((8, 8, 8, 8, 8), 1, [((0, 1), (0, 1)), ((2,), (2, 3)), ((3,), (4,))], owners=True)
        run((20, 10, 9, 8, 7), 1, [((0, 1), (0, 1)), ((2,), (2, 3)), ((3,), (4,))],
            owners=True, tokens_per_rank=18)
        run((7, 9), 2, [((0, 1, 2, 3), (1, 0))], owners=True)
        # Pure CP1 packs use one batched visual call even with unequal local video counts.
        for count, residency in ((8, "all"), (7, "vision")):
            groups = [((r,), tuple(range(2 * r, min(2 * r + 2, count)))) for r in range(4)]
            run((8,) * count, 1, groups, owners=True, sparse=True, residency=residency)
    finally:
        dist.destroy_process_group()
