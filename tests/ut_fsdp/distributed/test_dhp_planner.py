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

import importlib.util
import sys
from pathlib import Path
from unittest import TestCase

from test_dhp_cost import DHPTimeEstimator, degree_profile


# Load the pure planner without the training package's torch/NPU initialization.
_planner_path = (
    Path(__file__).resolve().parents[3]
    / "mindspeed_mm"
    / "fsdp"
    / "distributed"
    / "context_parallel"
    / "dhp_planner.py"
)
_planner_spec = importlib.util.spec_from_file_location("dhp_planner_unit", _planner_path)
assert _planner_spec is not None and _planner_spec.loader is not None
_planner = importlib.util.module_from_spec(_planner_spec)
sys.modules[_planner_spec.name] = _planner
_planner_spec.loader.exec_module(_planner)

DHPInfeasibleError = _planner.DHPInfeasibleError
plan_dhp_batch = _planner.plan_dhp_batch
plan_dhp_step = _planner.plan_dhp_step


class TestDHPPlanner(TestCase):
    def test_short_batch_prefers_cp1_when_ring_is_costly(self):
        plan = plan_dhp_batch([4, 4], total_ranks=2, tokens_per_rank=8, packed_ring=True,
                              estimate_group_time=lambda lengths, cp: 100 * cp)
        self.assertEqual([(g.sample_indices, g.cp_size) for g in plan.groups], [((0,), 1), ((1,), 1)])

    def test_short_batch_keeps_feasible_ring_without_cp1_measurements(self):
        estimator = DHPTimeEstimator.from_profile({"degrees": {2: degree_profile()}})
        plan = plan_dhp_batch([4, 4], total_ranks=2, tokens_per_rank=8, packed_ring=True,
                              time_estimator=estimator)
        self.assertEqual(tuple(g.cp_size for g in plan.groups), (2,))

    def test_long_sample_keeps_heterogeneous_ring(self):
        plan = plan_dhp_batch([14, 6, 4], total_ranks=3, tokens_per_rank=10, packed_ring=True,
                              estimate_group_time=lambda lengths, cp: sum(lengths) / cp)
        self.assertEqual(tuple(g.cp_size for g in plan.groups), (2, 1))

    def test_long_video_respects_per_rank_capacity_after_ring_padding(self):
        lengths = (33098, 8192, 8192, 4096, 4096)
        plan = plan_dhp_batch(lengths, total_ranks=8, tokens_per_rank=8192, packed_ring=True)
        self.assertEqual([group.cp_size for group in plan.groups], [5, 1, 1, 1])
        self.assertCountEqual((i for group in plan.groups for i in group.sample_indices), range(len(lengths)))
        for group in plan.groups:
            padded = sum(_planner.aligned_ring_length(lengths[i], group.cp_size) for i in group.sample_indices)
            self.assertLessEqual(padded, 8192 * group.cp_size)

    def test_packed_ring_replans_when_segment_padding_exhausts_capacity(self):
        # Four short rows fit a CP1 bin, but on a four-rank Ring they
        # would each need eight positions (32 total, capacity 16).
        plan = plan_dhp_batch([1, 1, 1, 1], total_ranks=4, tokens_per_rank=4, packed_ring=True)
        self.assertGreater(len(plan.groups), 1)
        self.assertEqual(sum(g.cp_size for g in plan.groups), 4)
        self.assertCountEqual((i for group in plan.groups for i in group.sample_indices), range(4))
        for group in plan.groups:
            self.assertLessEqual(len(group.sample_indices) * _planner.aligned_ring_length(1, group.cp_size),
                                 4 * group.cp_size)

    def test_packed_ring_can_run_more_samples_than_ranks(self):
        plan = plan_dhp_batch([6, 6, 2, 2], total_ranks=2, tokens_per_rank=8, packed_ring=True)
        self.assertEqual([g.sample_indices for g in plan.groups], [(0, 2), (1, 3)])
        self.assertEqual([g.cp_size for g in plan.groups], [1, 1])

    def test_packed_ring_can_merge_cp1_bins_that_need_a_wider_degree(self):
        plan = plan_dhp_batch([3, 4, 4], total_ranks=2, tokens_per_rank=6, packed_ring=True)
        self.assertEqual([(g.sample_indices, g.min_cp_size, g.cp_size) for g in plan.groups],
                         [((1, 2, 0), 2, 2)])

    def test_best_fit_decreasing_preserves_sample_indices(self):
        plan = plan_dhp_batch([6, 7, 2, 3, 2], total_ranks=2, tokens_per_rank=10)

        self.assertEqual([group.sample_indices for group in plan.groups], [(1, 3), (0, 2, 4)])
        self.assertEqual([group.cp_size for group in plan.groups], [1, 1])

    def test_first_sample_sets_a_multi_rank_minimum(self):
        plan = plan_dhp_batch([1500, 6000, 3000], total_ranks=3, tokens_per_rank=4096)

        self.assertEqual([group.sample_indices for group in plan.groups], [(1, 0), (2,)])
        self.assertEqual([group.min_cp_size for group in plan.groups], [2, 1])
        self.assertEqual([group.cp_size for group in plan.groups], [2, 1])

    def test_dynamic_programming_minimizes_slowest_group(self):
        times = {8: {1: 8, 2: 5}, 7: {1: 7, 2: 4}, 6: {1: 10, 2: 6}}

        plan = plan_dhp_batch(
            [8, 7, 6],
            total_ranks=4,
            tokens_per_rank=10,
            allowed_cp_sizes=(1, 2),
            estimate_group_time=lambda lengths, cp_size: times[lengths[0]][cp_size],
        )

        self.assertEqual([group.cp_size for group in plan.groups], [1, 1, 2])
        self.assertEqual([group.estimated_time for group in plan.groups], [8, 7, 6])
        self.assertEqual(plan.estimated_makespan, 8)

    def test_permitted_layout_is_enforced(self):
        for layout in [(2, 1, 1), (1, 1, 2)]:
            with self.subTest(layout=layout):
                plan = plan_dhp_batch(
                    [8, 7, 6],
                    total_ranks=4,
                    tokens_per_rank=10,
                    allowed_layouts=(layout,),
                )

                self.assertEqual(tuple(group.cp_size for group in plan.groups), layout)

    def test_minimizes_makespan_over_permitted_layouts(self):
        plan = plan_dhp_batch(
            [8, 7, 6],
            total_ranks=4,
            tokens_per_rank=10,
            allowed_layouts=((1, 1, 2), (2, 1, 1)),
        )

        self.assertEqual(tuple(group.cp_size for group in plan.groups), (2, 1, 1))
        self.assertEqual(plan.estimated_makespan, 49)

    def test_equal_cost_tie_is_deterministic(self):
        plan = plan_dhp_batch(
            [6, 6, 6],
            total_ranks=4,
            tokens_per_rank=10,
            allowed_cp_sizes=(2, 1),
            estimate_group_time=lambda lengths, cp_size: 1,
        )

        self.assertEqual([group.sample_indices for group in plan.groups], [(0,), (1,), (2,)])
        self.assertEqual([group.cp_size for group in plan.groups], [2, 1, 1])

    def test_three_short_samples_keep_one_group_per_layout_slot(self):
        for capacity in (8, 10):
            with self.subTest(capacity=capacity):
                plan = plan_dhp_batch([4, 4, 4], total_ranks=4, tokens_per_rank=capacity,
                                      allowed_layouts=[(2, 1, 1)])
                self.assertEqual([group.sample_indices for group in plan.groups], [(0,), (1,), (2,)])
                self.assertEqual([group.cp_size for group in plan.groups], [2, 1, 1])

    def test_automatic_layout_keeps_all_short_samples_in_distinct_groups(self):
        plan = plan_dhp_batch([4, 4, 4], total_ranks=4, tokens_per_rank=8, one_sample_per_group=True)

        self.assertEqual([group.sample_indices for group in plan.groups], [(0,), (1,), (2,)])
        self.assertEqual([group.cp_size for group in plan.groups], [2, 1, 1])

    def test_automatic_layout_rejects_insufficient_ranks_for_all_samples(self):
        with self.assertRaisesRegex(DHPInfeasibleError, "require at least 5 ranks"):
            plan_dhp_batch([17, 4, 4], total_ranks=4, tokens_per_rank=8, one_sample_per_group=True)

    def test_rejects_packing_that_exceeds_rank_budget(self):
        with self.assertRaisesRegex(DHPInfeasibleError, "require at least 3 ranks"):
            plan_dhp_batch([2400, 2000, 1200, 800, 800, 800], total_ranks=2, tokens_per_rank=4096)

    def test_rejects_allocations_that_leave_ranks_idle(self):
        with self.assertRaisesRegex(DHPInfeasibleError, "exactly 4 ranks"):
            plan_dhp_batch([8], total_ranks=4, tokens_per_rank=10, allowed_cp_sizes=(1, 2))

    def test_rejects_layout_that_violates_a_group_minimum(self):
        with self.assertRaisesRegex(DHPInfeasibleError, "No permitted layout"):
            plan_dhp_batch([18, 5], total_ranks=3, tokens_per_rank=10, allowed_layouts=((1, 2),))

    def test_rejects_invalid_layout(self):
        with self.assertRaisesRegex(ValueError, "Each allowed layout"):
            plan_dhp_batch([8], total_ranks=4, tokens_per_rank=10, allowed_layouts=((1, 1),))

    def test_rejects_invalid_estimator_output(self):
        for estimate in [-1, float("inf"), float("nan")]:
            with self.subTest(estimate=estimate):
                with self.assertRaisesRegex(ValueError, "finite nonnegative"):
                    plan_dhp_batch(
                        [8],
                        total_ranks=1,
                        tokens_per_rank=10,
                        estimate_group_time=lambda lengths, cp_size: estimate,
                    )

    def test_plan_dhp_step_balances_33_bins_into_5_microbatches(self):
        # W1 step-3 scenario: 33 full CP1 bins on 8 ranks -> M=5 with [7,7,7,6,6] bins (no tiny tail).
        lengths = [2600] * 33
        plans = plan_dhp_step(lengths, total_ranks=8, tokens_per_rank=2600, packed_ring=True)
        self.assertEqual(len(plans), 5)
        self.assertEqual(sorted((len(p.groups) for p in plans), reverse=True), [7, 7, 7, 6, 6])
        for p in plans:
            self.assertEqual(sum(g.cp_size for g in p.groups), 8)
        seen = [i for p in plans for g in p.groups for i in g.sample_indices]
        self.assertCountEqual(seen, range(33))

    def test_plan_dhp_step_15_bins_splits_8_and_7(self):
        # W3 GBS=64 scenario: 15 full bins on 8 ranks -> M=2 with [8, 7] bins.
        lengths = [32000] * 15
        plans = plan_dhp_step(lengths, total_ranks=8, tokens_per_rank=36000, packed_ring=True)
        self.assertEqual(len(plans), 2)
        self.assertEqual(sorted((len(p.groups) for p in plans), reverse=True), [8, 7])
        layouts = [tuple(sorted((g.cp_size for g in p.groups), reverse=True)) for p in plans]
        self.assertIn((1,) * 8, layouts)
        self.assertIn((2, 1, 1, 1, 1, 1, 1), layouts)
        self.assertCountEqual((i for p in plans for g in p.groups for i in g.sample_indices), range(15))

    def test_plan_dhp_step_w5_frozen_avoids_cp4_when_m1_fits(self):
        # 8 uniform 32K samples with T=80K pack into 4 bins -> M=1 with <2+2+2+2> instead of static M=2 <4+4>.
        lengths = [32500] * 8
        plans = plan_dhp_step(lengths, total_ranks=8, tokens_per_rank=80000, packed_ring=True)
        self.assertEqual(len(plans), 1)
        self.assertEqual(tuple(g.cp_size for g in plans[0].groups), (2, 2, 2, 2))
        self.assertCountEqual((i for g in plans[0].groups for i in g.sample_indices), range(8))

    def test_plan_dhp_step_mixed_min_cp_tight_packing(self):
        # Bins requiring min_cp=[5, 4, 4, 3] on 8 ranks must pack into M=2 ([5+3], [4+4]).
        lengths = [45, 35, 35, 25]
        plans = plan_dhp_step(lengths, total_ranks=8, tokens_per_rank=10, packed_ring=True)
        self.assertEqual(len(plans), 2)
        for p in plans:
            self.assertEqual(sum(g.cp_size for g in p.groups), 8)
            for g in p.groups:
                padded = sum(_planner.aligned_ring_length(lengths[i], g.cp_size) for i in g.sample_indices)
                self.assertLessEqual(padded, 10 * g.cp_size)
        self.assertCountEqual((i for p in plans for g in p.groups for i in g.sample_indices), range(4))

    def test_plan_dhp_step_rejects_oversized_single_sample(self):
        with self.assertRaisesRegex(DHPInfeasibleError, "exceeding total_ranks=4"):
            plan_dhp_step([50, 10], total_ranks=4, tokens_per_rank=10, packed_ring=True)

    def test_dual_candidate_prefers_balanced_cp1_on_uniform_and_moderate_skew(self):
        # W5 Frozen scenario: 8x32500 with T=80000 collapses into 4 bins under BFD,
        # but Dual-Candidate with cp1_advantage_ratio=1.2 chooses zero-comm <1x8>.
        plans = plan_dhp_step([32500] * 8, total_ranks=8, tokens_per_rank=80000,
                              packed_ring=True, cp1_advantage_ratio=1.2)
        self.assertEqual(len(plans), 1)
        self.assertEqual(tuple(g.cp_size for g in plans[0].groups), (1,) * 8)

        # W1/W3 7-bin collapse: 16 samples totaling <= 7*T should prefer 8-bin <1x8>
        # whenever Ring adds overhead over CP=1.
        lengths = [1000] * 16
        plans_short = plan_dhp_step(
            lengths, total_ranks=8, tokens_per_rank=2600, packed_ring=True,
            estimate_group_time=lambda ls, cp: sum(ls) / cp + (300.0 if cp > 1 else 0.0),
        )
        self.assertEqual(len(plans_short), 1)
        self.assertEqual(tuple(g.cp_size for g in plans_short[0].groups), (1,) * 8)

    def test_dual_candidate_preserves_heterogeneous_cp_on_extreme_bimodal_skew(self):
        # W4 Skew-32K scenario: 2x32000 + 30x700 with T=36000 keeps heterogeneous CP
        # even with cp1_advantage_ratio=1.2 because <1x8> quadratic cost is ~3x slower.
        lengths = [32000, 32000] + [700] * 30
        plans = plan_dhp_step(lengths, total_ranks=8, tokens_per_rank=36000,
                              packed_ring=True, cp1_advantage_ratio=1.2)
        self.assertEqual(len(plans), 1)
        self.assertTrue(any(g.cp_size >= 3 for g in plans[0].groups))
        self.assertCountEqual((i for g in plans[0].groups for i in g.sample_indices), range(len(lengths)))
