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

"""Runtime attention groups independent of the fixed FSDP mesh."""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DHPContext:
    group: Optional[dist.ProcessGroup]
    ranks: tuple[int, ...]
    rank: int

    @property
    def size(self) -> int:
        return len(self.ranks)


class DHPGroupRegistry:
    """Cache attention groups. Every world rank must register layouts in the same order."""

    def __init__(self, ranks=None):
        if not dist.is_initialized():
            raise RuntimeError("Initialize torch.distributed before creating DHP groups")
        world_size = dist.get_world_size()
        self._ranks = tuple(range(world_size) if ranks is None else ranks)
        if not self._ranks or tuple(sorted(set(self._ranks))) != self._ranks:
            raise ValueError("DHP ranks must be unique and sorted")
        if self._ranks[0] < 0 or self._ranks[-1] >= world_size:
            raise ValueError("A DHP rank is outside the world group")

        self._groups_by_layout = {}
        self._handles = {}

    def for_layout(self, layout, *, allow_create: bool) -> DHPContext:
        """Resolve an agreed layout, with collective creation allowed only during warmup."""
        layout = tuple(layout)
        if layout not in self._groups_by_layout:
            if not layout or any(type(size) is not int or size < 1 for size in layout):
                raise ValueError("DHP layouts must contain positive integer CP sizes")
            if sum(layout) != len(self._ranks):
                raise ValueError("Each DHP layout must cover the rank pool exactly")
            offset = 0
            groups = []
            for size in layout:
                groups.append(self._ranks[offset:offset + size])
                offset += size
            missing = [group for group in groups if len(group) > 1 and group not in self._handles]
            if missing and not allow_create:
                raise RuntimeError(
                    f"DHP layout {layout} requires groups {missing} not cached during warmup. "
                    "Use representative warmup batches or increase features.dhp.warmup_steps."
                )
            for group in missing:
                self._handles[group] = dist.new_group(ranks=list(group))
            self._groups_by_layout[layout] = tuple(groups)

        rank = dist.get_rank()
        for group in self._groups_by_layout[layout]:
            if rank in group:
                return DHPContext(self._handles.get(group), group, group.index(rank))
        raise ValueError(f"Rank {rank} is outside this DHP rank pool")


def zigzag_indices(seq_len: int, context: DHPContext, device=None) -> torch.Tensor:
    """Return the local token indices for one padded causal sequence."""
    if context.size == 0 or not 0 <= context.rank < context.size:
        raise ValueError("Invalid DHP group membership")
    if seq_len <= 0:
        raise ValueError("DHP sequence length must be positive")
    if context.size == 1:
        return torch.arange(seq_len, device=device)
    chunks = 2 * context.size
    if seq_len % chunks:
        raise ValueError(f"DHP Ring needs a sequence length divisible by {chunks}, got {seq_len}")
    start = context.rank
    end = chunks - 1 - start
    width = seq_len // chunks
    return torch.cat((
        torch.arange(start * width, (start + 1) * width, device=device),
        torch.arange(end * width, (end + 1) * width, device=device),
    ))


def packed_zigzag_indices(segment_lengths: tuple[int, ...], context: DHPContext, device=None) -> torch.Tensor:
    """Concatenate each segment's local causal positions in the packed token buffer."""
    if len(segment_lengths) == 1:
        return zigzag_indices(segment_lengths[0], context, device)
    offset = 0
    parts = []
    for length in segment_lengths:
        parts.append(zigzag_indices(length, context, device) + offset)
        offset += length
    return torch.cat(parts)
