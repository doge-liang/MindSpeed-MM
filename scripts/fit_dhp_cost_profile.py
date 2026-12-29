# Copyright 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Fit the DHP v1 group-time model from per-degree device measurements.

Usage: python scripts/fit_dhp_cost_profile.py observations.csv profile.json

Each CSV row describes one sequence at one CP degree. Use forward + backward
device times from the same model, training stage, dtype and link topology.
compute_ms and communication_ms are the separate component times before
subtracting overlap. attention_compute_ms and attention_communication_ms are
their attention-only subsets. length is the unpadded language sequence length,
and mask_factor is the same eta used by the training router. Measure P2P
bandwidth in bytes/ms. At CP1 both communication times are zero and bandwidth
may be blank. Each degree needs enough independent sequence lengths to identify
its coefficients. The output contains only degrees represented in the input.
If every row also has unprofiled_forward_backward_ms, refit only the compute
intercept (beta1) against these synchronized forward/backward measurements.
Pass --scope scope.json from the capture to bind the fit to its training scope.
"""

import argparse
import csv
from collections import defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
import runpy
from tempfile import NamedTemporaryFile

import numpy as np


TIMINGS = ("compute_ms", "communication_ms", "attention_compute_ms", "attention_communication_ms")
FIELDS = ("cp_size", "length", "mask_factor", "bandwidth_bytes_per_ms", *TIMINGS)
WALL_TIME = "unprofiled_forward_backward_ms"


def nonnegative_fit(design: np.ndarray, target: np.ndarray) -> list[float]:
    """Exact nonnegative least squares for the two- and three-term models.

    On the optimal face, the nonzero coefficients solve unconstrained least
    squares. With at most three terms it is cheap to check every such face.
    Normalize columns because token counts and their squares differ in scale.
    """
    scale = np.max(np.abs(design), axis=0)
    if not np.all(np.isfinite(design)) or np.any(scale == 0):
        raise ValueError("measurement features are zero or non-finite")
    design = design / scale
    n = design.shape[1]
    if np.linalg.matrix_rank(design) < n:
        raise ValueError("cannot identify coefficients: collect more distinct lengths for this degree")

    best = np.zeros(n)
    best_error = np.linalg.norm(target)
    for count in range(1, n + 1):
        for indices in combinations(range(n), count):
            columns = design[:, indices]
            values, _, _, _ = np.linalg.lstsq(columns, target, rcond=None)
            if np.any(values < 0):
                continue
            error = np.linalg.norm(columns @ values - target)
            if error < best_error:
                best_error = error
                best = np.zeros(n)
                best[list(indices)] = values
    return (best / scale).tolist()


def read_measurements(source: Path) -> dict:
    by_degree = defaultdict(list)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(FIELDS).difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"missing CSV columns: {', '.join(sorted(missing))}")
        for line, row in enumerate(reader, start=2):
            try:
                degree = int(row["cp_size"])
                length = int(row["length"])
                eta = float(row["mask_factor"])
                bandwidth = (row["bandwidth_bytes_per_ms"] or "").strip()
                times = [float(row[name]) for name in TIMINGS]
                if degree < 1 or length < 1 or not math.isfinite(eta) or eta < 0:
                    raise ValueError("invalid CP size, sequence length or mask factor")
                if any(not math.isfinite(t) or t < 0 for t in times):
                    raise ValueError("component times must be finite and nonnegative")
                compute, comm, attn_compute, attn_comm = times
                if attn_compute > compute or attn_comm > comm:
                    raise ValueError("attention component exceeds its total device time")
                if degree == 1 and comm != 0:
                    raise ValueError("CP1 cannot have Ring communication")
                bw = float(bandwidth) if bandwidth else None
                if (bw is None and degree > 1) or (bw is not None and (not math.isfinite(bw) or bw <= 0)):
                    raise ValueError("supply a positive measured bandwidth in bytes/ms for Ring communication")
                wall = float(row[WALL_TIME]) if WALL_TIME in reader.fieldnames else None
                if wall is not None and (not math.isfinite(wall) or wall <= 0):
                    raise ValueError(f"{WALL_TIME} must be positive for every row when present")
            except (TypeError, ValueError) as error:
                raise ValueError(f"{source}:{line}: {error}") from error
            by_degree[degree].append((length, eta, bw, compute, comm, attn_compute, attn_comm, wall))
    if not by_degree:
        raise ValueError(f"{source}: no measurements")
    return by_degree


def fit_compute_intercept(coefficients, comp_design, length, wall):
    """Least squares in beta1 >= 0 with the same overlap bound as the router."""
    compute_no_intercept = comp_design[:, :2] @ coefficients["compute"][:2]
    bw = coefficients["bandwidth_bytes_per_ms"]
    if bw is None:
        return max(0., float(np.mean(wall - compute_no_intercept)))
    comm_design = np.column_stack((length / bw, np.ones_like(length)))
    comm = comm_design @ coefficients["communication"]
    attn_comm = comm_design @ coefficients["attention_communication"]
    attn_compute = comp_design @ coefficients["attention_compute"]
    # T(b) = comm + max(b - threshold, 0), including clamping by total compute.
    threshold = np.minimum(np.minimum(attn_compute, attn_comm), comm) - compute_no_intercept
    breaks = sorted({0.0, *(float(t) for t in threshold if t > 0)})
    candidates = []
    for lo, hi in zip(breaks, breaks[1:] + [float("inf")]):
        active = threshold <= lo
        stationary = np.mean((wall - comm + threshold)[active]) if active.any() else lo
        candidates.append(float(np.clip(stationary, lo, hi)))
    return min(candidates, key=lambda b: np.linalg.norm(comm + np.maximum(b - threshold, 0) - wall))


def fit_profile(source: Path, scope=None) -> dict:
    degrees = {}
    for degree, rows in sorted(read_measurements(source).items()):
        length, eta, bw, compute, comm, attn_compute, attn_comm, wall = np.asarray(rows, dtype=float).T
        ones = np.ones_like(length)
        comp_design = np.column_stack(((1 + eta) * length ** 2, length, ones))
        try:
            result = {
                "compute": nonnegative_fit(comp_design, compute),
                "attention_compute": nonnegative_fit(comp_design, attn_compute),
                "communication": [0.0, 0.0],
                "attention_communication": [0.0, 0.0],
                "bandwidth_bytes_per_ms": None,
            }
            if degree > 1:
                comm_design = np.column_stack((length / bw, ones))
                result["communication"] = nonnegative_fit(comm_design, comm)
                result["attention_communication"] = nonnegative_fit(comm_design, attn_comm)
                result["bandwidth_bytes_per_ms"] = float(np.median(bw))
            if np.isfinite(wall).all():
                result["compute"][-1] = fit_compute_intercept(result, comp_design, length, wall)
        except ValueError as error:
            raise ValueError(f"CP{degree}: {error}") from error
        degrees[str(degree)] = result
    profile = {"degrees": degrees}
    if scope is not None:
        if not isinstance(scope, dict) or not scope:
            raise ValueError("scope must be a nonempty JSON object")
        profile["scope"] = scope
        # Share runtime validation without importing the accelerator training stack.
        cost = Path(__file__).resolve().parents[1] / "mindspeed_mm/fsdp/distributed/context_parallel/dhp_cost.py"
        runpy.run_path(str(cost))["DHPTimeEstimator"].from_profile(profile)
    return profile


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scope", type=Path, help="scope.json generated by the calibration capture")
    args = parser.parse_args()
    if args.measurements.resolve() == args.output.resolve():
        parser.error("the input CSV and output profile must have different paths")
    try:
        scope = json.loads(args.scope.read_text(encoding="utf-8-sig")) if args.scope else None
        profile = fit_profile(args.measurements, scope=scope)
        encoded = json.dumps(profile, indent=2, allow_nan=False) + "\n"
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    stream = NamedTemporaryFile("w", dir=args.output.parent, delete=False, encoding="utf-8")
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(encoded)
        temp.replace(args.output)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
