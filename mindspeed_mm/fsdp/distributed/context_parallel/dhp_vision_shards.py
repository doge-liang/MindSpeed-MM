# Copyright 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.
"""Route each merged visual row to the zigzag language shard consuming that row."""

from bisect import bisect_left
from dataclasses import dataclass

import torch
import torch.distributed as dist

from .dhp_planner import aligned_ring_length


def _row_spans(positions, length, degree, lane):
    if degree == 1:
        return ((0, len(positions)),)
    width = aligned_ring_length(length, degree) // (2 * degree)
    spans = []
    for block in (lane, 2 * degree - 1 - lane):
        start = bisect_left(positions, block * width)
        end = bisect_left(positions, (block + 1) * width)
        if start < end:
            spans.append((start, end))
    return spans


def _transfer(value, send, receive, output_rows):
    send_sizes = [sum(b - a for a, b in peer) for peer in send]
    recv_sizes = [sum(b - a for a, b in peer) for peer in receive]
    parts = [value[a:b] for peer in send for a, b in peer]
    if not parts:
        wire = value[:0].contiguous()
    elif len(parts) == 1:
        wire = parts[0].contiguous()
    else:
        wire = torch.cat(parts)
    received = value.new_empty((sum(recv_sizes), *value.shape[1:]))
    dist.all_to_all_single(received, wire, recv_sizes, send_sizes)
    # The model initially assembles full visual embeddings. Its language shard
    # never consumes the other rows. Keep their placeholders but send no data for them.
    result = value.new_zeros((output_rows, *value.shape[1:]))
    offset = 0
    for peer in receive:
        for start, end in peer:
            count = end - start
            result[start:end].copy_(received[offset:offset + count])
            offset += count
    return result


class _ExchangeVisualRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, plan):
        ctx.plan = plan
        ctx.source_rows = value.size(0)
        return _transfer(value, plan.send, plan.receive, sum(plan.target_rows))

    @staticmethod
    def backward(ctx, grad):
        # Exactly one rank consumed each visual row, so the inverse transfer
        # reconstructs the complete cotangent at the rank that ran the encoder.
        plan = ctx.plan
        return _transfer(grad, plan.receive, plan.send, ctx.source_rows), None


def _normalize_vision_levels(encoded):
    """Normalize encoder output into ``(levels_tuple, has_deepstack)``.

    Supports both Qwen3-VL-style ``((main,), deepstack_list)`` tuples and
    single-output vision encoders returning ``main`` or ``(main,)``.
    """
    if (
        isinstance(encoded, tuple)
        and len(encoded) == 2
        and isinstance(encoded[1], (list, tuple))
    ):
        main_part, deep = encoded
        main = main_part[0] if isinstance(main_part, (list, tuple)) else main_part
        return (main, *deep), True
    main = encoded[0] if isinstance(encoded, (list, tuple)) else encoded
    return (main,), False


@dataclass(frozen=True)
class ShardedVisionOwners:
    source_samples: tuple[int, ...]  # Unique videos staged on this rank.
    source_patches: tuple[int, ...]
    target_rows: tuple[int, ...]  # Merged row counts in language group order.
    send: tuple
    receive: tuple
    round_sources: tuple[int, ...] = (0,)  # Indices into source_samples.
    round_real: tuple[bool, ...] = (True,)

    @classmethod
    def from_plan(cls, groups, rank, lengths, patch_counts, merge_size, input_ids, video_token_id, *, row_counts=None):
        world = sum(g.cp_size for g in groups)
        pool = tuple(i for g in groups for i in g.sample_indices)
        n = len(pool)
        if not n or (all(g.cp_size == 1 for g in groups)
                     and len({len(g.sample_indices) for g in groups}) == 1):
            return None

        rounds = (n + world - 1) // world
        wave_slots = [[None] * world for _ in range(rounds)]
        cum_patches = [0] * world
        consumers = {}
        assigned = set()
        start = 0
        for group in groups:
            end = start + group.cp_size
            for sample, owner in zip(group.sample_indices, range(start, end)):
                wave_slots[0][owner] = sample
                cum_patches[owner] += patch_counts[sample]
                assigned.add(sample)
            for sample in group.sample_indices:
                consumers[sample] = (start, group.cp_size)
            if start <= rank < end:
                targets = group.sample_indices
                target_lane = rank - start
                target_degree = group.cp_size
            start = end

        remaining = iter(sorted(set(pool) - assigned, key=lambda i: (-patch_counts[i], -lengths[i], i)))
        for wave in wave_slots:
            free = sorted((r for r, sample in enumerate(wave) if sample is None), key=lambda r: (cum_patches[r], r))
            for owner, sample in zip(free, remaining):
                wave[owner] = sample
                cum_patches[owner] += patch_counts[sample]

        own_waves = tuple(wave[rank] for wave in wave_slots)
        own_real = tuple(sample for sample in own_waves if sample is not None)
        filler = min(own_real or targets or pool, key=patch_counts.__getitem__)
        wave_samples = tuple(sample if sample is not None else filler for sample in own_waves)
        round_real = tuple(sample is not None for sample in own_waves)
        source_samples = tuple(dict.fromkeys(wave_samples))
        source_index = {sample: i for i, sample in enumerate(source_samples)}
        round_sources = tuple(source_index[sample] for sample in wave_samples)

        rows = tuple(row_counts) if row_counts is not None else tuple(n // merge_size**2 for n in patch_counts)
        needed = set(targets) | set(own_real)
        positions = {i: (input_ids[i, :lengths[i]] == video_token_id).nonzero().flatten().tolist() for i in needed}
        send = [[] for _ in range(world)]
        offset = 0
        for sample in own_real:
            start, degree = consumers[sample]
            for lane in range(degree):
                spans = _row_spans(positions[sample], lengths[sample], degree, lane)
                send[start + lane].extend((a + offset, b + offset) for a, b in spans)
            offset += rows[sample]

        target_offsets = {}
        offset = 0
        for sample in targets:
            target_offsets[sample] = offset
            offset += rows[sample]
        receive = [[] for _ in range(world)]
        # Each peer sends in producer wave order, which can differ from language order.
        for producer, waves in enumerate(zip(*wave_slots, strict=True)):
            for sample in waves:
                if sample in target_offsets:
                    offset = target_offsets[sample]
                    spans = _row_spans(positions[sample], lengths[sample], target_degree, target_lane)
                    receive[producer].extend((a + offset, b + offset) for a, b in spans)
        return cls(source_samples, tuple(patch_counts[i] for i in source_samples), tuple(rows[i] for i in targets),
                   tuple(map(tuple, send)), tuple(map(tuple, receive)), round_sources, round_real)

    def encode(self, get_video_features, pixels, grid, context, *, grid_tuples=None):
        has_deepstack = True
        if len(self.round_sources) == 1 and self.round_real == (True,):
            if grid_tuples is None:
                encoded = get_video_features(pixels, grid)
            else:
                encoded = get_video_features(pixels, grid, (grid_tuples[0],))
            levels, has_deepstack = _normalize_vision_levels(encoded)
            produced = torch.stack(levels, dim=1)
        else:
            source_pixels = (pixels,)
            if len(self.source_patches) > 1:
                split_sizes = self.source_patches
                if grid is None and 0 < pixels.size(0) < sum(split_sizes):
                    # The grid-free encoder mock can accept already merged rows.
                    merge_area, remainder = divmod(sum(split_sizes), pixels.size(0))
                    if not remainder and all(count % merge_area == 0 for count in split_sizes):
                        split_sizes = tuple(count // merge_area for count in split_sizes)
                source_pixels = pixels.split(split_sizes)
            wave_outputs = []
            for src_idx, is_real in zip(self.round_sources, self.round_real, strict=True):
                sub_grid = None if grid is None else grid[src_idx:src_idx + 1]
                if grid_tuples is None:
                    encoded = get_video_features(source_pixels[src_idx], sub_grid)
                else:
                    encoded = get_video_features(source_pixels[src_idx], sub_grid, (grid_tuples[src_idx],))
                levels, has_deepstack = _normalize_vision_levels(encoded)
                stacked = torch.stack(levels, dim=1)
                # Keep the filler in autograd so FSDP2 visits its ViT in backward.
                wave_outputs.append(stacked if is_real else stacked[:0])
            produced = wave_outputs[0] if len(wave_outputs) == 1 else torch.cat(wave_outputs, dim=0)
        output = _ExchangeVisualRows.apply(produced, self)
        main, *deep = output.unbind(1)
        if has_deepstack:
            return main.split(self.target_rows), deep
        return main.split(self.target_rows)
