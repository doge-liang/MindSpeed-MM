# Copyright 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0
"""Extract component times from isolated Ascend forward/backward captures.

Capture one warmed forward and backward of ONE group, with no optimizer step,
evaluation, or other microbatches inside torch_npu.profiler.profile. Synchronize
the NPU before entering and before leaving the capture. Use one trace_view.json
per CP rank. Collect separate training captures at each length/degree.

Run `python scripts/extract_dhp_profile.py inspect trace_view.json` to list
processes and device events. Build a manifest with ordered rules that match
full process, event and (optional) thread names using regular expressions:

{"rules": [{"process": "Ascend Hardware", "event": ".*FlashAttention.*",
            "component": "attention_compute"}, ...],
 "observations": [{"cp_size": 2, "length": 4096, "grid_thw": [4, 24, 24],
                   "traces": ["rank0/trace_view.json", "rank1/trace_view.json"],
                   "bandwidth_bytes_per_ms": 12345}]}

Use one of grid_thw (Qwen video) and mask_factor (0 for causal text).
The bandwidth above is illustrative: measure sustained point-to-point payload
bytes per millisecond for this group/topology separately; CP1 needs no value.
Valid components are compute, attention_compute, communication,
attention_communication, ignore. Verify against the training operators that
HCCL P2P events originate from the CP group (exclude PP/FSDP traffic). Use
device kernels for compute and a single level of device CP communication;
exclude CPU launch, runtime waits, duplicated summary tracks, and optimizer
events. Cover every duration event in selected processes, with the more
specific rules first. Undeclared processes are excluded.

`python scripts/extract_dhp_profile.py extract manifest.json observations.csv`
produces the input for fit_dhp_cost_profile.py. Times are interval unions
within each component; attention contributes to the enclosing total. All
components in an observation come from the same rank, selected by longest
union of measured compute and communication activity.
"""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import json
from math import isfinite
from pathlib import Path
import re
import runpy


COST_MODULE = (Path(__file__).resolve().parents[1] / "mindspeed_mm" / "fsdp" /
               "distributed" / "context_parallel" / "dhp_cost.py")
COMPONENTS = ("compute", "attention_compute", "communication", "attention_communication")
FIELDS = ("cp_size", "length", "mask_factor", "bandwidth_bytes_per_ms",
          "compute_ms", "communication_ms", "attention_compute_ms", "attention_communication_ms")
WALL_TIME = "unprofiled_forward_backward_ms"


def device_events(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"), parse_float=Decimal)
    events = data["traceEvents"] if isinstance(data, dict) else data
    processes, threads = {}, {}
    for e in events:
        if e.get("ph") != "M":
            continue
        if e["name"] == "process_name":
            processes[e["pid"]] = e["args"]["name"]
        elif e["name"] == "thread_name":
            threads[e["pid"], e["tid"]] = e["args"]["name"]
    for e in events:
        if e.get("ph") == "X" and "dur" in e:
            yield processes.get(e["pid"], str(e["pid"])), threads.get((e["pid"], e["tid"]), str(e["tid"])), e


def union_ms(intervals):
    total = 0
    end = float("-inf")
    for start, stop in sorted(intervals):
        total += max(0, stop - max(end, start))
        end = max(end, stop)
    return float(total / 1000)


def compile_rules(specs):
    rules = []
    for spec in specs:
        component = spec["component"]
        if component not in (*COMPONENTS, "ignore"):
            raise ValueError(f"Unknown trace component {component}")
        rules.append((re.compile(spec["process"]), re.compile(spec.get("thread", ".*")),
                      re.compile(spec["event"]), component))
    return rules


def measure(path, rules):
    intervals = defaultdict(list)
    for process, thread, event in device_events(path):
        candidates = [(th, name, component) for proc, th, name, component in rules if proc.fullmatch(process)]
        if not candidates:
            continue
        for thread_pattern, name, component in candidates:
            if thread_pattern.fullmatch(thread) and name.fullmatch(event["name"]):
                break
        else:
            raise ValueError(f"{path}: unclassified device event {process}/{thread}/{event['name']}")
        if component != "ignore":
            # Ascend timestamps can be epoch microseconds with nanosecond
            # fractions; converting them to float first loses kernel duration.
            ts, dur = Decimal(event["ts"]), Decimal(event["dur"])
            if not ts.is_finite() or not dur.is_finite() or dur < 0:
                raise ValueError(f"{path}: invalid device timestamp or duration")
            intervals[component].append((ts, ts + dur))
    compute = intervals["compute"] + intervals["attention_compute"]
    communication = intervals["communication"] + intervals["attention_communication"]
    return union_ms(compute + communication), {
        "compute_ms": union_ms(compute), "communication_ms": union_ms(communication),
        "attention_compute_ms": union_ms(intervals["attention_compute"]),
        "attention_communication_ms": union_ms(intervals["attention_communication"]),
    }


def observation(row, directory, rules, mask_factor):
    cp_size, length = row["cp_size"], row["length"]
    if type(cp_size) is not int or type(length) is not int or min(cp_size, length) < 1:
        raise ValueError("cp_size and length must be positive integers")
    traces = [(directory / item).resolve() for item in row["traces"]]
    if len(traces) != cp_size or len(set(traces)) != cp_size:
        raise ValueError("Supply one distinct capture per CP rank")
    if ("grid_thw" in row) == ("mask_factor" in row):
        raise ValueError("Supply exactly one of grid_thw and mask_factor")
    eta = mask_factor(length, row["grid_thw"]) if "grid_thw" in row else row["mask_factor"]
    if not isfinite(eta) or not 0 <= eta <= 1:
        raise ValueError("Invalid mask factor")
    bandwidth = row.get("bandwidth_bytes_per_ms")
    if cp_size > 1 and (bandwidth is None or not isfinite(bandwidth) or bandwidth <= 0):
        raise ValueError("Supply measured P2P bandwidth in bytes/ms")
    samples = []
    for path in traces:
        wall, times = measure(path, rules)
        if not times["attention_compute_ms"] or (cp_size > 1 and not times["attention_communication_ms"]):
            raise ValueError(f"{path}: missing attention compute or multi-rank attention communication")
        if cp_size == 1 and times["communication_ms"]:
            raise ValueError(f"{path}: CP1 cannot have CP communication")
        samples.append((wall, times))
    _, critical_rank = max(samples, key=lambda sample: sample[0])
    result = dict(cp_size=cp_size, length=length, mask_factor=eta, bandwidth_bytes_per_ms=bandwidth, **critical_rank)
    if WALL_TIME in row:
        wall_ms = row[WALL_TIME]
        if type(wall_ms) not in (int, float) or not isfinite(wall_ms) or wall_ms <= 0:
            raise ValueError(f"Invalid {WALL_TIME}")
        result[WALL_TIME] = wall_ms
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("trace", type=Path)
    extract = commands.add_parser("extract")
    extract.add_argument("manifest", type=Path)
    extract.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "inspect":
        names = Counter((proc, thread, event["name"]) for proc, thread, event in device_events(args.trace))
        for labels, count in sorted(names.items()):
            print(*labels, count, sep="\t")
        return
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    rules = compile_rules(manifest["rules"])
    mask_factor = runpy.run_path(str(COST_MODULE))["qwen_video_mask_factor"]
    rows = [observation(row, args.manifest.parent, rules, mask_factor) for row in manifest["observations"]]
    if not rows:
        raise ValueError("No trace observations")
    if any((WALL_TIME in row) != (WALL_TIME in rows[0]) for row in rows):
        raise ValueError("Include unprofiled forward/backward timing for all cases or none")
    fields = (*FIELDS, WALL_TIME) if WALL_TIME in rows[0] else FIELDS
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
