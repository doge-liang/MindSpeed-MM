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

"""Move replicated vision outputs between fixed vision and dynamic text groups."""

from dataclasses import dataclass
from itertools import accumulate

import torch
import torch.distributed as dist

from mindspeed_mm.fsdp.distributed.context_parallel.dhp_runtime import DHPContext


@dataclass(frozen=True)
class VisionTransfer:
    source: DHPContext
    target: DHPContext
    direct: bool
    # Each fixed group encodes one sample. A language group may own several,
    # ordered exactly as its packed placeholders and DeepStack feature rows.
    destination: int
    producers: tuple[int, ...]
    source_rows: int
    target_rows: tuple[int, ...]

    @classmethod
    def same_group(cls, context):
        return cls(context, context, True, context.ranks[0], (context.ranks[0],), 0, ())

    @classmethod
    def from_plan(cls, source, target, groups, rows, source_sample, target_sample):
        target_samples = (target_sample,) if isinstance(target_sample, int) else tuple(target_sample)
        destinations = {}
        for group, leader in zip(groups, accumulate([0] + [g.cp_size for g in groups])):
            for sample in group.sample_indices:
                destinations[sample] = leader
        direct = all(group.cp_size == source.size and tuple(group.sample_indices) == (i,)
                     for i, group in enumerate(groups))
        return cls(source, target, direct, destinations[source_sample],
                   tuple(sample * source.size for sample in target_samples),
                   rows[source_sample], tuple(rows[sample] for sample in target_samples))


def _exchange_segments(value, source, target, send_peers, recv_peers, send_rows, recv_rows):
    """Move feature blocks between leaders, then broadcast in target sample order."""
    world = dist.get_world_size()
    rank = dist.get_rank()
    # Only ranks lacking real input or output need a dummy HCCL message. A
    # source/target leader handling a single peer can send its original buffer.
    dummy = int(source.rank != 0 or target.rank != 0)
    messages = [(rank, value[:1])] if dummy else []
    if source.rank == 0:
        messages.extend(zip(send_peers, value.split(send_rows)))
    messages.sort(key=lambda item: item[0])
    in_splits = [0] * world
    for peer, chunk in messages:
        in_splits[peer] += chunk.size(0)
    send = (messages[0][1] if len(messages) == 1 else torch.cat([chunk for _, chunk in messages])).contiguous()
    out_splits = [0] * world
    out_splits[rank] = dummy
    if target.rank == 0:
        for peer, rows in zip(recv_peers, recv_rows):
            out_splits[peer] += rows
    recv = value.new_empty((sum(out_splits), *value.shape[1:]))
    dist.all_to_all_single(recv, send, out_splits, in_splits)
    if target.rank == 0:
        by_peer = recv.split(out_splits)
        # One fixed source leader per sample. A self placeholder is present
        # only when that rank is not also a source leader.
        segments = [by_peer[peer] for peer in recv_peers]
        output = segments[0] if len(segments) == 1 else torch.cat(segments)
    else:
        output = value.new_empty((sum(recv_rows), *value.shape[1:]))
    if target.size > 1:
        dist.broadcast(output, src=target.ranks[0], group=target.group)
    return output


class _TransferVisionLevels(torch.autograd.Function):
    @staticmethod
    def forward(ctx, plan, *levels):
        ctx.plan = plan
        if plan.direct:
            return tuple(levels)
        return tuple(_exchange_segments(level, plan.source, plan.target, (plan.destination,), plan.producers,
                                        (plan.source_rows,), plan.target_rows) for level in levels)

    @staticmethod
    def backward(ctx, *grads):
        plan = ctx.plan
        results = []
        for grad in grads:
            # Source ViT produces a full merger replica on each of its ranks.
            # Each text rank contributes only the cotangent of its own token positions.
            orig_dtype = grad.dtype
            upcast = orig_dtype in (torch.float16, torch.bfloat16) and (not plan.direct or plan.source.size > 1)
            if upcast:
                grad = grad.to(torch.float32)
            if plan.direct:
                if plan.source.size > 1:
                    grad = grad.contiguous().clone()
                    dist.all_reduce(grad, group=plan.source.group)
                    grad.div_(plan.source.size)
            else:
                if plan.target.size > 1:
                    grad = grad.contiguous().clone()
                    dist.reduce(grad, dst=plan.target.ranks[0], group=plan.target.group)
                grad = _exchange_segments(grad, plan.target, plan.source, plan.producers, (plan.destination,),
                                          plan.target_rows, (plan.source_rows,))
                grad.div_(plan.source.size)
            results.append(grad.to(orig_dtype) if upcast else grad)
        return (None, *results)


def transfer_vision_levels(plan, main, deepstack):
    main, *deepstack = _TransferVisionLevels.apply(plan, main, *deepstack)
    return (main,), deepstack



class _LeaderVisionCotangent(torch.autograd.Function):
    """Use one full CP1 VJP per video; all replicas still participate in FSDP backward."""
    @staticmethod
    def forward(ctx, text_group, *levels):
        ctx.text_group = text_group
        return tuple(levels)

    @staticmethod
    def backward(ctx, *grads):
        group = ctx.text_group
        cotangents = []
        for grad in grads:
            if group.size > 1:
                # Each text owner contributes its disjoint positions. The leader
                # differentiates the full CP1 vision tower; FSDP averages weights once.
                orig_dtype = grad.dtype
                upcast = orig_dtype in (torch.float16, torch.bfloat16)
                if upcast:
                    grad = grad.to(torch.float32)
                grad = grad.contiguous().clone()
                dist.reduce(grad, dst=group.ranks[0], group=group.group)
                if group.rank != 0:
                    grad.zero_()
                if upcast:
                    grad = grad.to(orig_dtype)
            cotangents.append(grad)
        return (None, *cotangents)


def apply_cp1_leader_vjp(text_group, main, deepstack):
    levels = _LeaderVisionCotangent.apply(text_group, *main, *deepstack)
    return levels[:len(main)], list(levels[len(main):])
