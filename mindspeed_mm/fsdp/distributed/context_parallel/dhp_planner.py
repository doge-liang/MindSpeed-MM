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

"""Plan packed groups and context-parallel degrees without distributed state."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import inf, isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .dhp_cost import DHPTimeEstimator


class DHPInfeasibleError(ValueError):
    """The packed batch does not fit the available context-parallel layout."""


@dataclass(frozen=True)
class DHPGroup:
    sample_indices: tuple[int, ...]
    min_cp_size: int
    cp_size: int
    estimated_time: float


@dataclass(frozen=True)
class DHPPlan:
    groups: tuple[DHPGroup, ...]
    estimated_makespan: float


@dataclass
class _PackingBin:
    sample_indices: list[int]
    min_cp_size: int
    token_count: int


def _positive_int(value: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def aligned_ring_length(length: int, cp_size: int) -> int:
    """Each multi-rank causal segment needs two equal chunks per rank."""
    if cp_size == 1:
        return length
    multiple = 2 * cp_size
    return (length + multiple - 1) // multiple * multiple


def _fits_ring(lengths, degree, tokens_per_rank):
    return sum(aligned_ring_length(n, degree) for n in lengths) <= degree * tokens_per_rank


def _pack_best_fit_decreasing(
    sample_lengths: tuple[int, ...], tokens_per_rank: int, *, one_sample_per_group: bool,
    packed_ring: bool, minimum_groups: int = 1,
) -> list[_PackingBin]:
    groups: list[_PackingBin] = []
    sample_order = sorted(range(len(sample_lengths)), key=lambda index: -sample_lengths[index])
    for index in sample_order:
        length = sample_lengths[index]
        best_group = None
        best_remaining = inf
        if not one_sample_per_group and len(groups) >= minimum_groups:
            for group in groups:
                used = aligned_ring_length(length, group.min_cp_size) if packed_ring else length
                remaining = group.min_cp_size * tokens_per_rank - group.token_count - used
                if 0 <= remaining < best_remaining:
                    best_group = group
                    best_remaining = remaining

        if best_group is None:
            min_cp_size = (length + tokens_per_rank - 1) // tokens_per_rank
            used = aligned_ring_length(length, min_cp_size) if packed_ring else length
            groups.append(_PackingBin([index], min_cp_size, used))
        else:
            best_group.sample_indices.append(index)
            best_group.token_count += aligned_ring_length(length, best_group.min_cp_size) if packed_ring else length

    return groups


def _estimate_attention_work(sample_lengths: tuple[int, ...], cp_size: int) -> float:
    return sum(length**2 for length in sample_lengths) / cp_size


def _allocate_all_ranks(
    candidate_times: list[dict[int, float]], total_ranks: int
) -> tuple[int, ...]:
    prior = [inf] * (total_ranks + 1)
    prior[0] = 0.0
    paths: list[list[int | None]] = []
    for times in candidate_times:
        current = [inf] * (total_ranks + 1)
        choices: list[int | None] = [None] * (total_ranks + 1)
        for rank_count in range(total_ranks + 1):
            for cp_size, group_time in times.items():
                if cp_size > rank_count:
                    break
                makespan = max(prior[rank_count - cp_size], group_time)
                if makespan < current[rank_count]:
                    current[rank_count] = makespan
                    choices[rank_count] = cp_size
        prior = current
        paths.append(choices)

    if prior[total_ranks] == inf:
        raise DHPInfeasibleError(f"No context-parallel allocation uses exactly {total_ranks} ranks.")

    degrees = []
    remaining = total_ranks
    for choices in reversed(paths):
        cp_size = choices[remaining]
        assert cp_size is not None
        degrees.append(cp_size)
        remaining -= cp_size
    return tuple(reversed(degrees))


def _allocate_from_layouts(
    candidate_times: list[dict[int, float]], layouts: tuple[tuple[int, ...], ...]
) -> tuple[int, ...]:
    best_layout = None
    best_makespan = inf
    for layout in layouts:
        if len(layout) != len(candidate_times):
            continue
        makespan = max(times.get(cp_size, inf) for times, cp_size in zip(candidate_times, layout))
        if makespan < best_makespan:
            best_layout = layout
            best_makespan = makespan

    if best_layout is None:
        raise DHPInfeasibleError(f"No permitted layout fits the {len(candidate_times)} packed groups.")
    return best_layout


def plan_dhp_batch(
    sample_lengths: Sequence[int],
    *,
    total_ranks: int,
    tokens_per_rank: int,
    allowed_cp_sizes: Sequence[int] | None = None,
    allowed_layouts: Sequence[Sequence[int]] | None = None,
    estimate_group_time: Callable[[tuple[int, ...], int], float] | None = None,
    one_sample_per_group: bool = False,
    time_estimator: "DHPTimeEstimator | None" = None,
    mask_factors: Sequence[float] | None = None,
    packed_ring: bool = False,
    cp1_advantage_ratio: float = 1.0,
) -> DHPPlan:
    """Pack a microbatch, then minimize its slowest group's estimated time.

    Sample indices refer to the input order. Packing visits longer samples
    first, retaining input order for ties, and sizes each new group by the
    minimum number of ranks its first sample requires. Rank constraints
    apply to the allocation that follows packing.

    Each allowed layout lists the CP degree of every group in packing order
    and must cover exactly total_ranks. Keep each sample in its own group
    when explicitly requested or when every layout has one slot per sample. With no layout
    restriction, dynamic programming considers all splits using the allowed CP sizes. An
    estimator receives the unpadded lengths in a group and a candidate
    degree. Training supplies a profiled time_estimator (milliseconds) and
    mask factors in original sample order. Standalone attention-work replays
    retain their uncalibrated scoring when no estimator is supplied.

    Raises:
        ValueError: A length, capacity, degree, layout, or estimate is invalid.
        DHPInfeasibleError: The packed groups cannot use all ranks under
            the supplied constraints.
    """
    lengths = tuple(sample_lengths)
    if not lengths or any(not _positive_int(length) for length in lengths):
        raise ValueError("sample_lengths must contain positive integers.")
    if not _positive_int(total_ranks) or not _positive_int(tokens_per_rank):
        raise ValueError("total_ranks and tokens_per_rank must be positive integers.")
    if time_estimator is not None and estimate_group_time is not None:
        raise ValueError("Supply only one DHP time estimator")
    if mask_factors is not None and (time_estimator is None or len(mask_factors) != len(lengths)):
        raise ValueError("mask_factors requires a time_estimator and one factor per input sequence")

    if allowed_cp_sizes is None:
        cp_sizes = tuple(range(1, total_ranks + 1))
    else:
        cp_sizes = tuple(allowed_cp_sizes)
        if not cp_sizes or any(not _positive_int(cp_size) for cp_size in cp_sizes):
            raise ValueError("allowed_cp_sizes must contain positive integers.")
        cp_sizes = tuple(sorted(set(cp_sizes)))

    layouts = None
    if allowed_layouts is not None:
        layouts = tuple(tuple(layout) for layout in allowed_layouts)
        for layout in layouts:
            if any(not _positive_int(cp_size) for cp_size in layout) or sum(layout) != total_ranks:
                raise ValueError("Each allowed layout must use exactly total_ranks with positive CP sizes.")
        layouts = tuple(sorted(set(layouts)))

    if not isfinite(cp1_advantage_ratio) or cp1_advantage_ratio < 1.0:
        raise ValueError("cp1_advantage_ratio must be finite and at least 1.0.")

    if layouts and all(len(layout) == len(lengths) for layout in layouts):
        one_sample_per_group = True
    minimum_groups = 1
    while True:
        packed = _pack_best_fit_decreasing(lengths, tokens_per_rank, one_sample_per_group=one_sample_per_group,
                                           packed_ring=packed_ring, minimum_groups=minimum_groups)
        try:
            plan = _assign_groups(packed, lengths, total_ranks, tokens_per_rank, cp_sizes, layouts,
                                  estimate_group_time, time_estimator, mask_factors, packed_ring)
            if packed_ring and layouts is None and not one_sample_per_group:
                plan = _maybe_prefer_cp1(
                    plan, tuple(range(len(lengths))), lengths, total_ranks, tokens_per_rank, cp_sizes,
                    estimate_group_time, time_estimator, mask_factors, packed_ring,
                    cp1_advantage_ratio=cp1_advantage_ratio,
                )
            return plan
        except DHPInfeasibleError as exc:
            # Per-sample Ring padding can make a bin that fits at CP1 too big
            # at every usable wider degree. Repack with an additional seed.
            if not packed_ring or layouts is not None or one_sample_per_group:
                raise
            if len(packed) < min(len(lengths), total_ranks):
                minimum_groups = len(packed) + 1
                continue
            # BFD starts each bin at its seed's minimum degree. When there
            # are more bins than ranks, a wider group can still hold them all.
            if (len(packed) <= 1 or total_ranks not in cp_sizes
                    or not _fits_ring(lengths, total_ranks, tokens_per_rank)):
                raise DHPInfeasibleError(
                    f"BFD found no packed Ring assignment for {total_ranks} ranks "
                    f"with {tokens_per_rank} tokens per rank"
                ) from exc
            minimum_degree = next(d for d in cp_sizes if _fits_ring(lengths, d, tokens_per_rank))
            indices = sorted(range(len(lengths)), key=lambda i: -lengths[i])
            merged = _PackingBin(indices, minimum_degree, sum(lengths))
            return _assign_groups([merged], lengths, total_ranks, tokens_per_rank, cp_sizes, None,
                                  estimate_group_time, time_estimator, mask_factors, packed_ring)


def _assign_groups(packed, lengths, total_ranks, tokens_per_rank, cp_sizes, layouts,
                   estimate_group_time, time_estimator, mask_factors, packed_ring):
    minimum_ranks = sum(group.min_cp_size for group in packed)
    if minimum_ranks > total_ranks:
        raise DHPInfeasibleError(
            f"The packed groups require at least {minimum_ranks} ranks, but only {total_ranks} are available."
        )

    if layouts is not None:
        layouts = tuple(
            layout for layout in layouts
            if len(layout) == len(packed) and all(
                degree in cp_sizes and degree >= group.min_cp_size for degree, group in zip(layout, packed)
            )
        )
        if not layouts:
            raise DHPInfeasibleError(f"No permitted layout fits the {len(packed)} packed groups.")
    estimator = _estimate_attention_work if estimate_group_time is None else estimate_group_time
    candidate_times = []
    for slot, group in enumerate(packed):
        group_lengths = tuple(lengths[index] for index in group.sample_indices)
        group_masks = None if mask_factors is None else tuple(mask_factors[index] for index in group.sample_indices)
        times = {}
        # Leave enough ranks for every other group. A lone group uses the entire pool.
        min_size = total_ranks if len(packed) == 1 else group.min_cp_size
        max_size = total_ranks - (minimum_ranks - group.min_cp_size)
        degrees_for_group = cp_sizes if layouts is None else sorted({layout[slot] for layout in layouts})
        for cp_size in degrees_for_group:
            if min_size <= cp_size <= max_size:
                if packed_ring and not _fits_ring(group_lengths, cp_size, tokens_per_rank):
                    continue
                if time_estimator is None:
                    group_time = float(estimator(group_lengths, cp_size))
                else:
                    group_time = time_estimator.estimate(group_lengths, cp_size, group_masks)
                if not isfinite(group_time) or group_time < 0:
                    raise ValueError("estimate_group_time must return a finite nonnegative value.")
                times[cp_size] = group_time
        candidate_times.append(times)

    if layouts is None:
        degrees = _allocate_all_ranks(candidate_times, total_ranks)
    else:
        degrees = _allocate_from_layouts(candidate_times, layouts)

    groups = tuple(
        DHPGroup(tuple(group.sample_indices), group.min_cp_size, cp_size, times[cp_size])
        for group, cp_size, times in zip(packed, degrees, candidate_times)
    )
    return DHPPlan(groups, max(group.estimated_time for group in groups))


def _pack_balanced_cp1(
    sample_indices: tuple[int, ...],
    lengths: tuple[int, ...],
    total_ranks: int,
    tokens_per_rank: int,
    estimate_group_time: Callable[[tuple[int, ...], int], float] | None,
    time_estimator: "DHPTimeEstimator | None",
    mask_factors: Sequence[float] | None,
) -> list[_PackingBin] | None:
    """Pack samples into `total_ranks` balanced CP=1 bins via cost-guided LPT."""
    if len(sample_indices) < total_ranks:
        return None
    if any(lengths[i] > tokens_per_rank for i in sample_indices):
        return None
    order = sorted(sample_indices, key=lambda i: (-lengths[i], i))
    bins: list[list[int]] = [[] for _ in range(total_ranks)]
    loads = [0] * total_ranks
    costs = [0.0] * total_ranks
    estimator = _estimate_attention_work if estimate_group_time is None else estimate_group_time

    def _bin_cost(indices: list[int]) -> float:
        gl = tuple(lengths[i] for i in indices)
        if time_estimator is not None:
            gm = None if mask_factors is None else tuple(mask_factors[i] for i in indices)
            return time_estimator.estimate(gl, 1, gm)
        return float(estimator(gl, 1))

    for slot in range(total_ranks):
        idx = order[slot]
        bins[slot].append(idx)
        loads[slot] = lengths[idx]
        costs[slot] = _bin_cost(bins[slot])
    for idx in order[total_ranks:]:
        length = lengths[idx]
        feasible = [s for s in range(total_ranks) if loads[s] + length <= tokens_per_rank]
        if not feasible:
            return None
        slot = min(feasible, key=lambda s: (costs[s], loads[s], len(bins[s]), s))
        bins[slot].append(idx)
        loads[slot] += length
        costs[slot] = _bin_cost(bins[slot])
    return [_PackingBin(b, 1, load) for b, load in zip(bins, loads)]


def _maybe_prefer_cp1(
    plan: DHPPlan,
    sample_indices: tuple[int, ...],
    lengths: tuple[int, ...],
    total_ranks: int,
    tokens_per_rank: int,
    cp_sizes: tuple[int, ...],
    estimate_group_time: Callable[[tuple[int, ...], int], float] | None,
    time_estimator: "DHPTimeEstimator | None",
    mask_factors: Sequence[float] | None,
    packed_ring: bool,
    *,
    cp1_advantage_ratio: float = 1.0,
) -> DHPPlan:
    """Dual-Candidate check: compare multi-CP BFD plan against balanced zero-comm <1xN>."""
    if 1 not in cp_sizes or not any(g.cp_size > 1 for g in plan.groups):
        return plan
    if time_estimator is not None and 1 not in time_estimator.degrees:
        return plan
    cp1_bins = _pack_balanced_cp1(
        sample_indices, lengths, total_ranks, tokens_per_rank,
        estimate_group_time, time_estimator, mask_factors,
    )
    if cp1_bins is None:
        return plan
    try:
        cp1_plan = _assign_groups(
            cp1_bins, lengths, total_ranks, tokens_per_rank, (1,), ((1,) * total_ranks,),
            estimate_group_time, time_estimator, mask_factors, packed_ring,
        )
    except DHPInfeasibleError:
        return plan
    if cp1_plan.estimated_makespan < plan.estimated_makespan * cp1_advantage_ratio:
        return cp1_plan
    return plan


def _partition_bins_balanced(bins: list[_PackingBin], microbatches: int, total_ranks: int) -> list[list[_PackingBin]] | None:
    """Distribute atomic BFD bins evenly across microbatches while keeping sum(min_cp) <= total_ranks."""
    ordered = sorted(bins, key=lambda b: (-b.min_cp_size, -b.token_count, b.sample_indices[0]))
    for tight_ranks in (False, True):
        buckets: list[list[_PackingBin]] = [[] for _ in range(microbatches)]
        rank_sums = [0] * microbatches
        tok_sums = [0] * microbatches
        ok = True
        for b in ordered:
            feasible = [i for i in range(microbatches) if rank_sums[i] + b.min_cp_size <= total_ranks]
            if not feasible:
                ok = False
                break
            if tight_ranks:
                target = min(feasible, key=lambda i: (total_ranks - rank_sums[i] - b.min_cp_size, len(buckets[i]), i))
            else:
                target = min(feasible, key=lambda i: (len(buckets[i]), rank_sums[i], tok_sums[i], i))
            buckets[target].append(b)
            rank_sums[target] += b.min_cp_size
            tok_sums[target] += b.token_count
        if ok and all(buckets):
            return buckets
    return None


def plan_dhp_step(
    sample_lengths: Sequence[int],
    *,
    total_ranks: int,
    tokens_per_rank: int,
    allowed_cp_sizes: Sequence[int] | None = None,
    estimate_group_time: Callable[[tuple[int, ...], int], float] | None = None,
    time_estimator: "DHPTimeEstimator | None" = None,
    mask_factors: Sequence[float] | None = None,
    packed_ring: bool = True,
    cp1_advantage_ratio: float = 1.0,
) -> tuple[DHPPlan, ...]:
    """Paper Fig. 3 dynamic micro-batch planner: GBS BFD -> minimal balanced M -> per-microbatch 2D DP."""
    lengths = tuple(sample_lengths)
    if not lengths or any(not _positive_int(length) for length in lengths):
        raise ValueError("sample_lengths must contain positive integers.")
    if not _positive_int(total_ranks) or not _positive_int(tokens_per_rank):
        raise ValueError("total_ranks and tokens_per_rank must be positive integers.")
    if not isfinite(cp1_advantage_ratio) or cp1_advantage_ratio < 1.0:
        raise ValueError("cp1_advantage_ratio must be finite and at least 1.0.")
    if time_estimator is not None and estimate_group_time is not None:
        raise ValueError("Supply only one DHP time estimator")
    if mask_factors is not None and (time_estimator is None or len(mask_factors) != len(lengths)):
        raise ValueError("mask_factors requires a time_estimator and one factor per input sequence")

    if allowed_cp_sizes is None:
        cp_sizes = tuple(range(1, total_ranks + 1))
    else:
        cp_sizes = tuple(allowed_cp_sizes)
        if not cp_sizes or any(not _positive_int(cp_size) for cp_size in cp_sizes):
            raise ValueError("allowed_cp_sizes must contain positive integers.")
        cp_sizes = tuple(sorted(set(cp_sizes)))

    # Step 1: Global-batch BFD atomic sequence grouping.
    packed = _pack_best_fit_decreasing(
        lengths, tokens_per_rank, one_sample_per_group=False, packed_ring=packed_ring, minimum_groups=1
    )
    if any(group.min_cp_size > total_ranks for group in packed):
        worst = max(group.min_cp_size for group in packed)
        raise DHPInfeasibleError(
            f"A sample requires at least {worst} ranks with {tokens_per_rank} tokens per rank, "
            f"exceeding total_ranks={total_ranks}."
        )

    # Step 2 & 3: Find minimal feasible M with balanced bin counts, then run 2D DP per microbatch.
    min_m = max(1, (sum(group.min_cp_size for group in packed) + total_ranks - 1) // total_ranks)
    for m in range(min_m, len(packed) + 1):
        buckets = _partition_bins_balanced(packed, m, total_ranks)
        if buckets is None:
            continue
        plans: list[DHPPlan] = []
        all_ok = True
        for bucket in buckets:
            try:
                plan = _assign_groups(
                    bucket, lengths, total_ranks, tokens_per_rank, cp_sizes, None,
                    estimate_group_time, time_estimator, mask_factors, packed_ring,
                )
            except DHPInfeasibleError:
                # Ring segment padding can overflow a widened bin; repack just this microbatch's samples.
                sub_indices = tuple(i for group in bucket for i in group.sample_indices)
                sub_lengths = tuple(lengths[i] for i in sub_indices)
                sub_masks = None if mask_factors is None else tuple(mask_factors[i] for i in sub_indices)
                try:
                    local_plan = plan_dhp_batch(
                        sub_lengths,
                        total_ranks=total_ranks,
                        tokens_per_rank=tokens_per_rank,
                        allowed_cp_sizes=cp_sizes,
                        estimate_group_time=estimate_group_time,
                        time_estimator=time_estimator,
                        mask_factors=sub_masks,
                        packed_ring=packed_ring,
                    )
                except DHPInfeasibleError:
                    all_ok = False
                    break
                remapped = tuple(
                    DHPGroup(tuple(sub_indices[j] for j in g.sample_indices), g.min_cp_size, g.cp_size, g.estimated_time)
                    for g in local_plan.groups
                )
                plan = DHPPlan(remapped, local_plan.estimated_makespan)
            sub_indices = tuple(i for group in plan.groups for i in group.sample_indices)
            plan = _maybe_prefer_cp1(
                plan, sub_indices, lengths, total_ranks, tokens_per_rank, cp_sizes,
                estimate_group_time, time_estimator, mask_factors, packed_ring,
                cp1_advantage_ratio=cp1_advantage_ratio,
            )
            plans.append(plan)
        if all_ok:
            return tuple(plans)

    raise DHPInfeasibleError(
        f"Could not partition {len(packed)} BFD bins across {total_ranks} ranks with {tokens_per_rank} tokens per rank."
    )
