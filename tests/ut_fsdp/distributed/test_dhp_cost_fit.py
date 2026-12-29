# Copyright 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

import csv
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
fitter = runpy.run_path(str(ROOT / "scripts/fit_dhp_cost_profile.py"))
capture = runpy.run_path(str(ROOT / "scripts/profile_dhp_qwen.py"))
estimator = runpy.run_path(str(ROOT / "mindspeed_mm/fsdp/distributed/context_parallel/dhp_cost.py"))


class TestFitDHPCost(unittest.TestCase):
    def fit(self, rows, with_wall=False, scope=None):
        with TemporaryDirectory() as temp:
            source = Path(temp) / "observations.csv"
            with source.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow((*fitter["FIELDS"], fitter["WALL_TIME"]) if with_wall else fitter["FIELDS"])
                writer.writerows(rows)
            return fitter["fit_profile"](source, scope=scope)

    def test_calibration_to_runtime_with_mask_and_bandwidth(self):
        rows = []
        for degree in (1, 3):
            for length, eta in [(64, 0), (96, .4), (128, 0), (200, .2)]:
                q = (1 + eta) * length ** 2
                comp = q / (200 * degree) + length / 10 + 2
                attn_comp = q / (1000 * degree) + length / 50 + 0.5
                if degree == 1:
                    bw, comm, attn_comm = None, 0, 0
                else:
                    bw = 100 if length < 100 else 200
                    comm, attn_comm = 40 * length / bw + 3, 30 * length / bw + 2
                rows.append([degree, length, eta, bw, comp, comm, attn_comp, attn_comm])
        fit = self.fit(rows)
        predictor = estimator["DHPTimeEstimator"].from_profile(fit)
        self.assertEqual(predictor.degrees, (1, 3))
        self.assertEqual(fit["degrees"]["3"]["bandwidth_bytes_per_ms"], 150)
        length, eta = 150, 0.3
        q = (1 + eta) * length ** 2
        self.assertAlmostEqual(predictor.estimate([length], 1, [eta]), q / 200 + length / 10 + 2)
        expected_3 = q / 600 + length / 10 + 2 + 43 - min(q / 3000 + length / 50 + .5, 32)
        self.assertAlmostEqual(predictor.estimate([length], 3, [eta]), expected_3)

    def test_unidentifiable_measurements_report_degree(self):
        with self.assertRaisesRegex(ValueError, "CP2: cannot identify"):
            self.fit([[2, 128, 0, 120, 40, 14, 10, 3]] * 4)

    def test_constrained_fit_refits_instead_of_clipping(self):
        # Straight-line fit gives a negative intercept. The least-squares
        # optimum with nonnegative coefficients has a different slope.
        design = np.array([[1, 1], [2, 1], [3, 1]], dtype=float)
        target = np.array([0, 1, 2])
        slope, offset = fitter["nonnegative_fit"](design, target)
        self.assertAlmostEqual(slope, 8 / 14)
        self.assertEqual(offset, 0)

    def test_wall_time_refits_only_compute_intercept(self):
        rows = []
        for length in (100, 300, 1000, 2000):
            compute = .01 * length ** 2 + .1 * length + 3
            rows.append([1, length, 0, None, compute, 0, compute / 2, 0])
        kernel = self.fit(rows)
        scope = dict(world_size=8, input_modality="video", vision_cp=2, vision_trainable=True)
        wall = self.fit([row + [row[4] + 7] for row in rows], with_wall=True, scope=scope)
        self.assertEqual(wall["scope"], scope)
        self.assertAlmostEqual(wall["degrees"]["1"]["compute"][2], 10)
        uncorrected = kernel["degrees"]["1"]
        self.assertAlmostEqual(uncorrected["compute"][2], 3)
        uncorrected["compute"][2] = wall["degrees"]["1"]["compute"][2]
        self.assertEqual(uncorrected, wall["degrees"]["1"])
        with self.assertRaises(ValueError):
            self.fit([row + [None] for row in rows], with_wall=True)

    def test_fit_accounts_for_active_overlap_clamp(self):
        length = np.array([1., 2., 10.])
        design = np.column_stack((length ** 2, length, np.ones_like(length)))
        coeff = dict(compute=[0, 1, 0], attention_compute=[0, 0, 20], communication=[0, 10],
                     attention_communication=[0, 10], bandwidth_bytes_per_ms=100)
        beta = fitter["fit_compute_intercept"](coeff, design, length, [10, 11, 19])
        self.assertAlmostEqual(beta, 9)

    def test_calibration_layout_preserves_fixed_vision_group_count(self):
        layout = capture["measurement_layout"]
        self.assertEqual(layout(8, 3), (3, 3, 2))
        self.assertEqual(layout(8, 3, 2), (3, 2, 2, 1))
        self.assertEqual(layout(8, 5, 2), (5, 1, 1, 1))
        self.assertEqual(layout(8, 8, 8), (8,))
        with self.assertRaises(ValueError):
            layout(8, 6, 2)


if __name__ == "__main__":
    unittest.main()
