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

import warnings
from pathlib import Path
from runpy import run_path
from unittest import TestCase

from dhp_cost_fixture import cost_profile

_source = Path(__file__).resolve().parents[3] / "mindspeed_mm/fsdp/distributed/context_parallel"
_cost = run_path(str(_source / "dhp_cost.py"))
DHPTimeEstimator = _cost["DHPTimeEstimator"]
qwen_video_mask_factor = _cost["qwen_video_mask_factor"]
plan_dhp_batch = run_path(str(_source / "dhp_planner.py"))["plan_dhp_batch"]


def degree_profile(**overrides):
    return {
        "compute": [1, 2, 3],
        "communication": [8, 3],
        "attention_compute": [0.25, 0.25, 0],
        "attention_communication": [2, 1],
        "bandwidth_bytes_per_ms": 4,
        **overrides,
    }


class TestDHPTimeEstimator(TestCase):
    def test_warns_on_increasing_quadratic_compute_without_rejecting_profile(self):
        profile = {"degrees": {
            "4": degree_profile(compute=[1.06, 0, 0]),
            "2": degree_profile(compute=[1, 0, 0]),
        }}
        with self.assertWarnsRegex(UserWarning, r"CP=2.*CP=4.*extrapolation"):
            estimator = DHPTimeEstimator.from_profile(profile)
        self.assertEqual(estimator.degrees, (2, 4))

    def test_zero_quadratic_baseline_ignores_roundoff(self):
        profile = {"degrees": {
            "2": degree_profile(compute=[0, 1, 0]),
            "4": degree_profile(compute=[1e-12, 0.5, 0]),
        }}
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            DHPTimeEstimator.from_profile(profile)

    def test_video_mask_counts_visible_pairs_before_spatial_merging(self):
        # 4 LM tokens give 10 causal pairs. For each of 2 frames, a 2x2
        # patch grid contributes 10 causal pairs and 6 additional full pairs.
        self.assertEqual(qwen_video_mask_factor(4, (2, 2, 2)), 12 / 30)
        self.assertEqual(qwen_video_mask_factor(4, (2, 1, 1)), 0)

    def test_packed_group_sums_masked_work_and_charges_one_intercept(self):
        estimator = DHPTimeEstimator.from_profile({"degrees": {"2": degree_profile()}})
        # Q=5²+2*3²=43, L=8. Compute=62 ms, communication=19 ms,
        # attention compute=12.75 ms and attention communication=5 ms.
        self.assertEqual(estimator.estimate([5, 3], 2, [0, 1]), 76)
        self.assertEqual(estimator.estimate([5, 3], 2), 67)

    def test_overlap_can_be_limited_by_attention_compute(self):
        profile = degree_profile(attention_compute=[0, 0, 2])
        estimator = DHPTimeEstimator.from_profile({"degrees": {2: profile}})
        self.assertEqual(estimator.estimate([5, 3], 2, [0, 1]), 79)

    def test_overlap_is_bounded_by_available_time_during_extrapolation(self):
        profile = degree_profile(attention_compute=[5, 0, 0], attention_communication=[50, 10])
        estimator = DHPTimeEstimator.from_profile({"degrees": {2: profile}})
        self.assertEqual(estimator.estimate([5, 3], 2, [0, 1]), 62)

    def test_per_degree_cost_changes_the_single_sequence_routing_decision(self):
        first = degree_profile(compute=[1, 0, 0], communication=[0, 0], attention_communication=[0, 0],
                               bandwidth_bytes_per_ms=None)
        second = degree_profile(compute=[0.5, 0, 0], communication=[0, 60], attention_communication=[0, 0])
        estimator = DHPTimeEstimator.from_profile({"degrees": {1: first, 2: second}})
        self.assertEqual(estimator.degrees, (1, 2))
        self.assertEqual(estimator.estimate([8], 1), 64)
        plan = plan_dhp_batch([8, 7], total_ranks=3, tokens_per_rank=16, one_sample_per_group=True,
                              time_estimator=estimator)
        # Assigning CP2 to the first group costs 92 ms, versus 84.5 ms for the second.
        self.assertEqual([group.cp_size for group in plan.groups], [1, 2])
        self.assertEqual(plan.estimated_makespan, 84.5)

    def test_same_length_samples_keep_their_own_video_masks_in_planner(self):
        estimator = DHPTimeEstimator.from_profile(cost_profile())
        # Descending-length sort moves row 1 ahead of row 0. Two equal-length
        # rows then compete for the extra rank; their full masks differ.
        simple = qwen_video_mask_factor(12, (1, 2, 2))
        large = qwen_video_mask_factor(12, (1, 4, 4))
        for factors, expected in [([0, simple, large], [1, 2, 1]), ([0, large, simple], [2, 1, 1])]:
            plan = plan_dhp_batch([5, 12, 12], total_ranks=4, tokens_per_rank=16, one_sample_per_group=True,
                                  time_estimator=estimator, mask_factors=factors)
            self.assertEqual([g.sample_indices for g in plan.groups], [(1,), (2,), (0,)])
            self.assertEqual([g.cp_size for g in plan.groups], expected)

    def test_an_explicit_layout_only_requires_degrees_in_feasible_layouts(self):
        estimator = DHPTimeEstimator.from_profile({"degrees": {2: degree_profile()}})
        # In the second candidate the first sample cannot fit CP1. The only
        # executable layout is (2, 2), so CP1 and CP3 need no measurements.
        plan = plan_dhp_batch([15, 8], total_ranks=4, tokens_per_rank=8, one_sample_per_group=True,
                              allowed_layouts=[(2, 2), (1, 3)], time_estimator=estimator)
        self.assertEqual([g.cp_size for g in plan.groups], [2, 2])

    def test_profile_scope_matches_each_video_execution_context(self):
        profile = {"degrees": {2: degree_profile()}, "scope": {
            "input_modality": "video", "world_size": 8, "vision_cp": 2, "vision_trainable": True,
        }}
        estimator = DHPTimeEstimator.from_profile(profile)
        estimator.check_scope(8, 2, True)
        for size, cp, stage, field in ((4, 2, True, "world_size"), (8, None, True, "input_modality"),
                                       (8, 1, True, "vision_cp"), (8, 2, False, "vision_trainable"),
                                       (8, 2, None, "vision_trainable")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                estimator.check_scope(size, cp, stage)
        del profile["scope"]
        DHPTimeEstimator.from_profile(profile).check_scope(4, None, None)

    def test_invalid_measurements_are_rejected(self):
        for degree, row in (
            ("0", degree_profile()),
            ("1", degree_profile()),
            ("2", degree_profile(bandwidth_bytes_per_ms=None)),
            ("2", degree_profile(bandwidth_bytes_per_ms=0)),
            ("2", degree_profile(compute=[1, float("nan"), 0])),
            ("2", degree_profile(communication=[1])),
        ):
            with self.subTest(degree=degree, row=row), self.assertRaises(ValueError):
                DHPTimeEstimator.from_profile({"degrees": {degree: row}})

    def test_invalid_mask_and_unprofiled_degree_are_rejected(self):
        estimator = DHPTimeEstimator.from_profile({"degrees": {2: degree_profile()}})
        for degree, masks in ((1, None), (2, [0]), (2, [0, -1])):
            with self.subTest(degree=degree, masks=masks), self.assertRaises(ValueError):
                estimator.estimate([5, 3], degree, masks)
