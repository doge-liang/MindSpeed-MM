# Copyright 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.
"""Calibrate the Qwen video benchmark's actual FSDP2 forward/backward.

Run in the pinned MindSpeed-MM checkout with torchrun --standalone
--nproc-per-node=8. --benchmark-tools points to the benchmark's qwen_video.py
and train-smoke.py. --manifest contains independent packed calibration videos.
At each requested CP degree, the target group processes one video. The rest
of the eight-rank FSDP mesh performs the same forward/backward with companion
groups, including when the CP degree does not divide eight. These are fixed
measurement assignments; no cost model or optimizer updates are needed.

Pass --rules rules.json (an ordered list, or {"rules": [...]}) to export one
observations.csv for fit_dhp_cost_profile.py. By default only one capture is
kept on disk at a time. Use --keep-traces to retain the traces for inspection.
--vision-cp sets the vision tower degree used during the measured pass. A
--companion-index reserves the selected video for the target group and feeds
the other language groups a real companion (e.g. a short video). Failed
extractions can be retried from retained.json after correcting its rules.
"""
import argparse
from contextlib import nullcontext
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import shutil
from time import perf_counter
from types import SimpleNamespace


def load_benchmark_module(path):
    spec = importlib.util.spec_from_file_location(path.stem.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def measurement_layout(world, degree, vision_cp=1):
    if min(world, degree, vision_cp) < 1 or degree > world or world % vision_cp:
        raise ValueError(f"Invalid world/degree/vision_cp: {world}/{degree}/{vision_cp}")
    if vision_cp > 1:
        # Fixed vision groups determine K. The language groups partition the same ranks.
        others = world // vision_cp - 1
        if others == 0 and degree == world:
            return (degree,)
        if others == 0 or world - degree < others:
            raise ValueError(f"CP{degree} cannot fit {world // vision_cp} groups on {world} ranks")
        width, extras = divmod(world - degree, others)
        return (degree,) + (width + 1,) * extras + (width,) * (others - extras)
    count, remainder = divmod(world, degree)
    return (degree,) * count + ((remainder,) if remainder else ())


def measure_bandwidth(context, payload_bytes, repeats, torch, dist):
    if context.size == 1:
        return None
    device = torch.device("npu", torch.npu.current_device())
    send = torch.zeros(payload_bytes, device=device, dtype=torch.uint8)
    recv = torch.empty_like(send)
    following = context.ranks[(context.rank + 1) % context.size]
    previous = context.ranks[(context.rank - 1) % context.size]
    send_op = dist.P2POp(dist.isend, send, following, context.group)
    recv_op = dist.P2POp(dist.irecv, recv, previous, context.group)
    operations = [send_op, recv_op] if context.rank % 2 == 0 else [recv_op, send_op]

    def exchange():
        for request in dist.batch_isend_irecv(operations):
            request.wait()

    exchange()
    torch.npu.synchronize()
    dist.barrier(group=context.group)
    start = torch.npu.Event(enable_timing=True)
    stop = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        exchange()
    stop.record()
    torch.npu.synchronize()
    ms = torch.tensor([start.elapsed_time(stop)], device=device)
    dist.all_reduce(ms, op=dist.ReduceOp.MAX, group=context.group)
    return payload_bytes * repeats / ms.item()


def load_video(inputs, row, video):
    tensor_file = inputs / row["file"]
    if tensor_file.suffix != ".zst":
        with tensor_file.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != row["sha256"]:
                raise ValueError(f"Tensor checksum mismatch for {tensor_file}")
    item = video.unpack_input(tensor_file, row, verify=True)
    if item["input_ids"].numel() != row["input_tokens"]:
        raise ValueError("Calibration language length differs from manifest")
    return item


def make_prepared(items, layout, router):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from mindspeed_mm.fsdp.distributed.context_parallel.dhp_planner import DHPGroup, DHPPlan
    from mindspeed_mm.fsdp.train.dhp_text import _DHPSourceBatch

    ids = [item["input_ids"].flatten() for item in items]
    labels = [item["labels"].flatten() for item in items]
    batch = dict(input_ids=pad_sequence(ids, batch_first=True),
                 labels=pad_sequence(labels, batch_first=True, padding_value=-100),
                 video_grid_thw=torch.cat([item["video_grid_thw"].reshape(1, 3) for item in items]),
                 pixel_values_videos=torch.cat([item["pixel_values_videos"] for item in items]))
    lengths = tuple(seq.numel() for seq in ids)
    offsets, vision_cp, video_samples = router._video_offsets(batch, lengths)
    mask = torch.arange(batch["input_ids"].size(1))[None, :] < torch.tensor(lengths)[:, None]
    source = _DHPSourceBatch(batch, lengths, mask, offsets, vision_cp, video_samples)
    minima = [(n + router.tokens_per_rank - 1) // router.tokens_per_rank for n in lengths]
    if any(cp < min_cp for cp, min_cp in zip(layout, minima, strict=True)):
        raise ValueError(f"Lengths {lengths} exceed per-rank capacity for calibration layout {layout}")
    # Force the layout being calibrated without requiring an existing cost profile.
    groups = tuple(DHPGroup((i,), minima[i], cp, 0.) for i, cp in enumerate(layout))
    valid_tokens = sum(int((seq[1:] != -100).sum()) for seq in labels)
    if not valid_tokens:
        raise ValueError("Calibration video has no supervised labels")
    routed = router._route_host(DHPPlan(groups, 0.), source, batch["labels"][:, 1:], valid_tokens)
    return router._bind_context(routed, allow_create=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark-tools", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for this calibration run")
    parser.add_argument("--degrees", type=int, nargs="+", required=True)
    parser.add_argument("--indices", type=int, nargs="+", required=True, help="Zero-based manifest row indices")
    parser.add_argument("--stage", choices=["trainable", "frozen"], required=True)
    parser.add_argument("--vision-cp", type=int, default=1)
    parser.add_argument("--companion-index", type=int)
    parser.add_argument("--companion-manifest", type=Path, help="Optional separate tensor manifest for the companion")
    parser.add_argument("--companion-inputs", type=Path, help="Optional separate tensor root for the companion")
    parser.add_argument("--tokens-per-rank", type=int, default=8192)
    parser.add_argument("--warmup", type=int, default=1, help="Untraced forward/backward calls per condition")
    parser.add_argument("--bandwidth-bytes", type=int, default=8 * 1024 ** 2)
    parser.add_argument("--bandwidth-repeats", type=int, default=8)
    parser.add_argument("--rules", type=Path)
    parser.add_argument("--keep-traces", action="store_true")
    args = parser.parse_args()
    if not args.rules and not args.keep_traces:
        parser.error("supply --rules to extract measurements, or --keep-traces for inspection")
    if any(not 1 <= d <= 8 for d in args.degrees) or min(args.indices) < 0:
        parser.error("invalid degree or manifest index")
    if len(set(args.indices)) != len(args.indices) or len(set(args.degrees)) != len(args.degrees):
        parser.error("degrees and manifest indices must each be unique")
    if min(args.warmup, args.bandwidth_bytes, args.bandwidth_repeats) < 1:
        parser.error("warmup, bandwidth payload and repeats must be positive")
    if args.companion_index is None and (args.companion_manifest or args.companion_inputs):
        parser.error("companion paths require --companion-index")
    if args.companion_index is not None and args.companion_index < 0:
        parser.error("companion index must be nonnegative")
    return args


def main():
    opts = parse_args()
    import torch
    import torch.distributed as dist
    from torch_npu import profiler as npu_prof
    from mindspeed_mm.fsdp.distributed.context_parallel.dhp_cost import qwen_video_mask_factor
    from mindspeed_mm.fsdp.utils.utils import configure_hsdp_gradient_sync

    world = int(os.environ["WORLD_SIZE"])
    if world != 8:
        raise ValueError("Use the Qwen benchmark's eight-rank FSDP mesh")
    layouts = {d: measurement_layout(world, d, opts.vision_cp) for d in opts.degrees}
    rows = json.loads(opts.manifest.read_text(encoding="utf-8"))
    selected = [(idx, rows[idx]) for idx in opts.indices]
    extract = runpy.run_path(str(Path(__file__).with_name("extract_dhp_profile.py")))
    specs = json.loads(opts.rules.read_text(encoding="utf-8")) if opts.rules else []
    specs = specs["rules"] if isinstance(specs, dict) else specs
    rules = extract["compile_rules"](specs)
    base = load_benchmark_module(opts.benchmark_tools / "train-smoke.py")
    video = load_benchmark_module(opts.benchmark_tools / "qwen_video.py")
    companion = None
    if opts.companion_index is not None:
        companion_rows = json.loads(opts.companion_manifest.read_text(encoding="utf-8")) if opts.companion_manifest else rows
        companion_row = companion_rows[opts.companion_index]
        companion = load_video(opts.companion_inputs or opts.inputs, companion_row, video)
    config = base.configuration(SimpleNamespace(mode="dhp-text", steps=1, length=opts.tokens_per_rank,
                                                pretrained=False))
    config.model.model_name_or_path = str(opts.pretrained)
    config.model.freeze = ["model.visual"] if opts.stage == "frozen" else []
    config.training.load = str(opts.pretrained)
    config.training.load_format = "hf"
    config.training.no_load_optim = config.training.no_load_rng = True
    config.features.dhp.fixed_vision_cp = opts.vision_cp
    if opts.vision_cp > 1:
        config.features.dhp.samples_per_step = world // opts.vision_cp
    config.training.gradient_accumulation_steps = 1
    config.training.compute_distributed_training(config.parallel)
    trainer = base.Trainer(args=config, dataloader_provider=lambda _: [])
    engine, rank = trainer.trainer, dist.get_rank()
    scope = dict(world_size=world, input_modality="video", vision_cp=opts.vision_cp,
                 vision_trainable=opts.stage == "trainable")
    if rank == 0:
        opts.output.mkdir(parents=True, exist_ok=False)
        (opts.output / "scope.json").write_text(json.dumps(scope, indent=2), encoding="utf-8")
    dist.barrier()
    engine.model.train()
    if engine.on_train_start:
        engine.on_train_start()
    summaries = []
    extraction_errors = []
    handler = npu_prof.tensorboard_trace_handler
    for degree in opts.degrees:
        layout = layouts[degree]
        context = engine.dhp_router.groups.for_layout(layout, allow_create=True)
        sampling = rank < degree
        bw = measure_bandwidth(context, opts.bandwidth_bytes, opts.bandwidth_repeats, torch, dist) if sampling else None
        for index, row in selected:
            item = load_video(opts.inputs, row, video)
            secondary = item if companion is None else companion
            items = [item] + [secondary] * (len(layout) - 1)
            prepared = make_prepared(items, layout, engine.dhp_router)
            targets = row["supervised"] + (len(layout) - 1) * (
                row["supervised"] if companion is None else companion_row["supervised"])
            if prepared.context.ranks != context.ranks or prepared.valid_tokens != targets:
                raise ValueError("Calibration input disagrees with the requested group or supervision count")

            def forward_backward():
                engine.optimizer.zero_grad()
                configure_hsdp_gradient_sync(engine.model, True)
                return engine._dhp_forward_backward(prepared, prepared.valid_tokens)

            for _ in range(opts.warmup):
                forward_backward()

            # A separate uninstrumented measurement for checking model estimates,
            # including H2D and the FSDP synchronizations in this training path.
            engine.optimizer.zero_grad()
            configure_hsdp_gradient_sync(engine.model, True)
            dist.barrier()
            torch.npu.synchronize()
            started = perf_counter()
            engine._dhp_forward_backward(prepared, prepared.valid_tokens)
            torch.npu.synchronize()
            measured_ms = (perf_counter() - started) * 1000
            if sampling and context.size > 1:
                device = torch.device("npu", torch.npu.current_device())
                ms = torch.tensor(measured_ms, dtype=torch.float32, device=device)
                dist.all_reduce(ms, op=dist.ReduceOp.MAX, group=context.group)
                measured_ms = ms.item()
            case = f"cp{degree}-video{index}"
            directory = opts.output / case
            if rank == 0:
                directory.mkdir()
            per_rank = directory / f"rank{rank}"
            capture = (npu_prof.profile(
                activities=[npu_prof.ProfilerActivity.CPU, npu_prof.ProfilerActivity.NPU],
                experimental_config=npu_prof._ExperimentalConfig(profiler_level=npu_prof.ProfilerLevel.Level1),
                on_trace_ready=handler(str(per_rank), analyse_flag=True),
            ) if sampling else nullcontext())
            # Gradient reset and configuration should not be counted as model kernels.
            engine.optimizer.zero_grad()
            configure_hsdp_gradient_sync(engine.model, True)
            dist.barrier()
            torch.npu.synchronize()
            with capture:
                engine._dhp_forward_backward(prepared, prepared.valid_tokens)
                torch.npu.synchronize()
            dist.barrier()
            if rank == 0:
                paths = []
                for r in range(degree):
                    files = list((directory / f"rank{r}").rglob("trace_view.json"))
                    if len(files) != 1:
                        raise RuntimeError(f"Expected a single trace_view.json under {directory}/rank{r}")
                    paths.append(str(files[0].resolve().relative_to(opts.output.resolve())))
                obs = dict(cp_size=degree, length=item["input_ids"].numel(),
                           grid_thw=item["video_grid_thw"].flatten().tolist(), traces=paths,
                           bandwidth_bytes_per_ms=bw, manifest_index=index, video=row["video"],
                           unprofiled_forward_backward_ms=measured_ms, layout=layout,
                           companion_index=opts.companion_index)
                if opts.rules:
                    # Write the pending capture before parsing the trace. An interrupted
                    # parse can be retried without reading previously removed captures.
                    retained_path = opts.output / "retained.json"
                    retained = [r for r in summaries if "extraction_error" in r]
                    recovery = dict(observations=retained + [obs], rules=specs, scope=scope)
                    retained_path.write_text(json.dumps(recovery, indent=2), encoding="utf-8")
                    try:
                        result = extract["observation"](obs, opts.output, rules, qwen_video_mask_factor)
                    except (OSError, KeyError, ValueError) as exc:
                        obs["extraction_error"] = str(exc)
                        extraction_errors.append(case)
                        retained_path.write_text(json.dumps(recovery, indent=2), encoding="utf-8")
                        print(f"Retaining {case} for offline extraction: {exc}", flush=True)
                    else:
                        csv_path = opts.output / "observations.csv"
                        with csv_path.open("a", encoding="utf-8", newline="") as f:
                            writer = csv.DictWriter(f, fieldnames=(*extract["FIELDS"], extract["WALL_TIME"]))
                            if f.tell() == 0:
                                writer.writeheader()
                            writer.writerow(result)
                        if retained:
                            recovery["observations"] = retained
                            retained_path.write_text(json.dumps(recovery, indent=2), encoding="utf-8")
                        else:
                            retained_path.unlink()
                if not opts.keep_traces and "extraction_error" not in obs:
                    shutil.rmtree(directory)
                    del obs["traces"]
                summaries.append(obs)
                (opts.output / "captures.json").write_text(json.dumps({
                    "observations": summaries, "rules": specs, "stage": opts.stage,
                    "pretrained": str(opts.pretrained), "source_manifest": str(opts.manifest),
                    "fixed_vision_cp": opts.vision_cp, "fully_shard_parallel_size": world, "scope": scope,
                    "companion_manifest": str(opts.companion_manifest or opts.manifest),
                }, indent=2), encoding="utf-8")
                print(f"Captured {case} length={obs['length']} layout={layout}", flush=True)
            dist.barrier()
    dist.destroy_process_group()
    if rank == 0 and extraction_errors:
        raise SystemExit(f"Correct the rules in retained.json and extract it to a separate CSV: {', '.join(extraction_errors)}")


if __name__ == "__main__":
    main()
