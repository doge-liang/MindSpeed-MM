"""Check DHP routing and live subgroup collectives with four Gloo or HCCL ranks."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from dhp_cost_fixture import cost_profile, router_config


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check_three_short_samples(router_class, rank, device):
    router = router_class(router_config(3))
    ids = torch.arange(1, 13, device=device).view(3, 4)
    batch = {"input_ids": ids, "labels": ids.clone(), "sample_ids": torch.tensor([301, 302, 303], device=device)}
    routed = router.prepare(batch)

    expected_row = (0, 0, 1, 2)[rank]
    expected_labels = ([2, -100], [3, 4], [6, 7, 8, -100], [10, 11, 12, -100])
    assert routed.layout == (2, 1, 1)
    assert routed.context.ranks == ((0, 1) if rank < 2 else (rank,))
    assert torch.equal(routed.input_ids, ids[expected_row:expected_row + 1])
    assert routed.local_labels.tolist() == [expected_labels[rank]]
    assert routed.valid_tokens == 9


def check_packed_labels(router_class, rank, device):
    # A one-token row contributes no label even though its first token is supervised in the input.
    lengths = [1, 7, 5]
    ids = torch.arange(100, 121, device=device).view(3, 7)
    mask = torch.arange(7, device=device)[None, :] < torch.tensor(lengths, device=device)[:, None]
    batch = dict(input_ids=ids, labels=ids.clone(), attention_mask=mask, sample_ids=ids[:, 0])
    result = router_class(router_config(3, tokens_per_rank=16, sequence_packing=True)).prepare(batch)
    assert result.sample_indices == (1, 2, 0)
    assert result.segment_lengths == (8, 8, 8) and result.layout == (4,)
    assert result.valid_tokens == 10
    # Each local segment owns one early and one late position of its own 8-token buffer.
    expected = []
    for sample in result.sample_indices:
        for position in (rank, 7 - rank):
            expected.append(ids[sample, position + 1].item() if position + 1 < lengths[sample] else -100)
    assert result.local_labels.tolist() == [expected]
    assert result.attention_mask.reshape(3, 8).sum(1).tolist() == [7, 5, 1]


def check_profile_changes_routing(router_class, device):
    ids = torch.arange(24, device=device).view(3, 8)
    lengths = torch.tensor([8, 7, 6], device=device)
    pool = dict(input_ids=ids, labels=ids.clone(), sample_ids=torch.arange(3, device=device),
                attention_mask=torch.arange(8, device=device)[None, :] < lengths[:, None])
    assert router_class(router_config(3)).prepare(pool).layout == (2, 1, 1)

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "profile.json"
        profile = cost_profile()
        profile["scope"] = {"world_size": 4, "input_modality": "text"}
        # Raising the exposed CP2 communication startup makes it cheaper to
        # allocate the second rank to the shortest sample (78 vs 84.5 or 92).
        profile["degrees"]["2"]["communication"] = [0, 60]
        path.write_text(json.dumps(profile), encoding="utf-8")
        cfg = router_config(3)
        cfg.cost_profile_path = str(path)
        assert router_class(cfg).prepare(pool).layout == (1, 1, 2)
        if dist.get_rank() == 3:
            # This small difference preserves the winning layout but must not
            # allow the ranks to start training with inconsistent estimators.
            profile["degrees"]["2"]["communication"][1] = 61
        path.write_text(json.dumps(profile), encoding="utf-8")
        try:
            router_class(cfg).prepare(pool)
        except ValueError as error:
            assert "same DHP logical batch" in str(error), error
        else:
            raise AssertionError("Different CP profiles must be rejected before creating groups")
        if dist.get_rank() == 3:
            del profile["degrees"]["2"]
        path.write_text(json.dumps(profile), encoding="utf-8")
        try:
            router_class(cfg).prepare(pool)
        except ValueError as error:
            assert "2" in str(error) and "profile" in str(error).lower(), error
        else:
            raise AssertionError("Missing CP=2 calibration must fail before creating groups")


def check_equal_length_video_masks(router_class, device):
    config = SimpleNamespace(vision_start_token_id=120, vision_end_token_id=121,
                             image_token_id=122, video_token_id=123,
                             vision_config=SimpleNamespace(in_channels=3, temporal_patch_size=2,
                                                           patch_size=4, spatial_merge_size=2))
    for widths, layout in (([4, 16, 4], (1, 2, 1)), ([16, 4, 4], (2, 1, 1))):
        # All three LM sequences contain 12 tokens. Only the spatial full
        # attention mask differs, so moving the larger frame moves CP2.
        ids = torch.ones((3, 12), dtype=torch.long, device=device)
        for i, width in enumerate(widths):
            frame = [120] + [123] * (width // 4) + [121]
            ids[i, :len(frame)] = torch.tensor(frame, device=device)
        pool = dict(input_ids=ids, labels=ids.clone(), sample_ids=torch.arange(3, device=device),
                    video_grid_thw=torch.tensor([[1, 2, width // 2] for width in widths], device=device),
                    pixel_values_videos=torch.ones((sum(widths), 96), device=device))
        router = router_class(router_config(3, tokens_per_rank=16, fixed_vision_cp=1), config)
        assert router.prepare(pool).layout == layout

    with TemporaryDirectory() as tmp:
        cfg = router_config(3, tokens_per_rank=16, fixed_vision_cp=1)
        path = Path(tmp) / "video-profile.json"
        cfg.cost_profile_path = str(path)
        profile = cost_profile()
        profile["scope"] = {"world_size": 4, "input_modality": "video", "vision_cp": 1,
                            "vision_trainable": False}
        path.write_text(json.dumps(profile), encoding="utf-8")
        assert router_class(cfg, config, vision_trainable=False).prepare(pool).layout == layout
        try:
            router_class(cfg, config, vision_trainable=True).prepare(pool)
        except ValueError as error:
            assert "vision_trainable" in str(error), error
        else:
            raise AssertionError("A frozen vision profile must reject trainable video input")


def check_warmup_and_group_reuse(router_class, rank, device):
    ids = torch.arange(1, 23, device=device).view(2, 11)
    batch = {
        "input_ids": ids,
        "labels": ids.clone(),
        "sample_ids": torch.tensor([301, 302], device=device),
    }
    positions = torch.arange(11, device=device).unsqueeze(0)
    balanced_mask = positions < torch.tensor([[5], [5]], device=device)
    skewed_mask = positions < torch.tensor([[11], [4]], device=device)
    with patch.object(dist, "new_group", wraps=dist.new_group) as new_group:
        router = router_class(router_config(2, warmup_steps=2))
        assert new_group.call_count == 0
        batch["attention_mask"] = skewed_mask if rank == 3 else balanced_mask
        try:
            router.prepare(batch)
        except ValueError as exc:
            assert "same DHP logical batch" in str(exc), exc
        else:
            raise AssertionError("Ranks with different layouts must collectively reject the batch")
        assert new_group.call_count == 0

        batch["attention_mask"] = balanced_mask
        balanced = router.prepare(batch)
        assert balanced.layout == (2, 2)
        assert balanced.context.ranks == ((0, 1) if rank < 2 else (2, 3))
        assert balanced.valid_tokens == 8

        batch["attention_mask"] = skewed_mask
        skewed = router.prepare(batch)
        assert skewed.layout == (3, 1)
        assert skewed.context.ranks == ((0, 1, 2) if rank < 3 else (3,))
        assert skewed.valid_tokens == 13
        if rank < 3:
            marker = torch.tensor([rank], dtype=torch.int32, device=device)
            gathered = [torch.empty_like(marker) for _ in skewed.context.ranks]
            dist.all_gather(gathered, marker, group=skewed.context.group)
            assert tuple(tensor.item() for tensor in gathered) == (0, 1, 2)

        batch["attention_mask"] = balanced_mask
        reused = router.prepare(batch)
        assert reused.context.group is balanced.context.group
        assert [call.kwargs["ranks"] for call in new_group.call_args_list] == [[0, 1], [2, 3], [0, 1, 2]]

        batch["attention_mask"] = skewed_mask
        assert router.prepare(batch).context.group is skewed.context.group
        assert new_group.call_count == 3

        short_warmup = router_class(router_config(2))
        batch["attention_mask"] = balanced_mask
        short_warmup.prepare(batch)
        assert new_group.call_count == 5
        batch["attention_mask"] = skewed_mask
        try:
            short_warmup.prepare(batch)
        except RuntimeError as exc:
            assert "(0, 1, 2)" in str(exc) and "not cached during warmup" in str(exc), exc
        else:
            raise AssertionError("An uncached group must be rejected on every rank after warmup")
        assert new_group.call_count == 5

        mismatched_warmup = router_class(router_config(2, warmup_steps=0 if rank == 3 else 1))
        try:
            mismatched_warmup.prepare(batch)
        except ValueError as exc:
            assert "agree whether DHP group warmup is active" in str(exc), exc
        else:
            raise AssertionError("Different warmup phases must be rejected before creating any group")
        assert new_group.call_count == 5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "npu"), default="cpu")
    args = parser.parse_args()
    if args.device == "npu":
        import torch_npu  # noqa: F401 - register the NPU and HCCL backend

        local_rank = int(os.environ["LOCAL_RANK"])
        torch.npu.set_device(local_rank)
        device, backend = torch.device("npu", local_rank), "hccl"
    else:
        device, backend = torch.device("cpu"), "gloo"
    # This infrastructure check needs only PyTorch, not the model and NPU packages.
    fsdp = Path(__file__).resolve().parents[3] / "mindspeed_mm" / "fsdp"
    cp = fsdp / "distributed" / "context_parallel"
    namespace = "mindspeed_mm.fsdp.distributed.context_parallel."
    load_source(namespace + "dhp_cost", cp / "dhp_cost.py")
    load_source(namespace + "dhp_planner", cp / "dhp_planner.py")
    load_source(namespace + "dhp_vision_shards", cp / "dhp_vision_shards.py")
    load_source(namespace + "dhp_runtime", cp / "dhp_runtime.py")
    load_source(namespace + "fixed_vision", cp / "fixed_vision.py")
    router_class = load_source("dhp_text", fsdp / "train" / "dhp_text.py").DHPTextRouter

    dist.init_process_group(backend)
    try:
        if dist.get_world_size() != 4:
            raise ValueError("Run this test with four ranks")
        rank = dist.get_rank()
        check_three_short_samples(router_class, rank, device)
        check_packed_labels(router_class, rank, device)
        check_profile_changes_routing(router_class, device)
        check_equal_length_video_masks(router_class, device)
        check_warmup_and_group_reuse(router_class, rank, device)
        router = router_class(router_config(3))
        lengths = torch.tensor([11, 7, 6], device=device)
        ids = torch.arange(1, 34, device=device).view(3, 11)
        batch = {
            "input_ids": ids,
            "labels": ids.clone(),
            "attention_mask": torch.arange(11, device=device).unsqueeze(0) < lengths.unsqueeze(1),
            "sample_ids": torch.tensor([301, 302, 303], device=device),
        }
        routed = router.prepare(batch)
        assert routed.layout == (2, 1, 1)
        assert routed.valid_tokens == 21
        assert routed.context.ranks == ((0, 1) if rank < 2 else (rank,))
        expected_labels = ([2, 3, 4, 11, -100, -100], [5, 6, 7, 8, 9, 10], [13, 14, 15, 16, 17, 18, -100],
                           [24, 25, 26, 27, 28, -100])
        assert routed.local_labels.tolist() == [expected_labels[rank]], routed.local_labels
        context = routed.context
        if context.size > 1:
            marker = torch.tensor([rank], dtype=torch.int32, device=device)
            gathered = [torch.empty_like(marker) for _ in context.ranks]
            dist.all_gather(gathered, marker, group=context.group)
            assert tuple(int(tensor.item()) for tensor in gathered) == context.ranks

        if rank == 3:
            batch["input_ids"] = ids.clone()
            batch["input_ids"][0, 0] += 100
        try:
            router.prepare(batch)
        except ValueError as exc:
            assert "same DHP logical batch" in str(exc), exc
        else:
            raise AssertionError("Different replicas must be rejected on every rank")
        if rank == 0:
            print(f"PASS: 4-rank {backend.upper()} DHP routing, warmup group creation, "
                  "cache-only reuse after warmup, subgroup communication and label ownership")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
