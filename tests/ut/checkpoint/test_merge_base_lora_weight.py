from argparse import Namespace
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file

from checkpoint.common.merge_base_lora_weight import lora_merge_to_base, merge_model
from checkpoint.vlm_model.converters.qwen3vl_megatron import ConvertVppMMConfigQwen3, Qwen3VLMegatronConverter


def split_adapter(prefix):
    weights = {}
    for projection, output in (("q", [1, 2, 3, 4]), ("k", [5, 6]), ("v", [7, 8])):
        weights[f"{prefix}.lora_qkv_A.default.{projection}.weight"] = torch.tensor([[1., 2.]])
        weights[f"{prefix}.lora_qkv_B.default.{projection}.weight"] = torch.tensor(output).float()[:, None]
    return weights


def test_split_qkv_merge_uses_config_from_converted_base(tmp_path):
    hf_dir, base_dir, lora_dir, output_dir = [tmp_path / name for name in ("hf", "base", "lora", "merged")]
    hf_dir.mkdir()
    config = json.dumps({
        "model_type": "qwen3_vl",
        "text_config": {"num_hidden_layers": 1, "hidden_size": 2, "num_attention_heads": 8,
                        "num_key_value_heads": 4, "head_dim": 1},
        "vision_config": {"depth": 1, "deepstack_visual_indexes": []},
    }, indent=2)
    (hf_dir / "config.json").write_text(config, encoding="utf-8")
    save_file({
        f"model.language_model.layers.0.self_attn.{proj}_proj.weight": torch.zeros(rows, 2)
        for proj, rows in (("q", 8), ("k", 4), ("v", 4))
    }, hf_dir / "model.safetensors")
    Qwen3VLMegatronConverter.hf_to_mm(ConvertVppMMConfigQwen3(
        mm_dir=base_dir,
        hf_config={"hf_dir": hf_dir},
        parallel_config={"tp_size": 2, "llm_pp_layers": [[1]], "vit_pp_layers": [[1]]},
    ))
    assert (base_dir / "config.json").read_text(encoding="utf-8") == config

    layer = "text_decoder.decoder.layers.0.self_attention.linear_qkv"
    for rank in ("mp_rank_00", "mp_rank_01"):
        shard = lora_dir / "release" / rank / "model_optim_rng.pt"
        shard.parent.mkdir(parents=True)
        torch.save({"model": split_adapter(layer)}, shard)
    merge_model(base_dir, lora_dir, output_dir, 1, 2, lora_target_modules=["linear_qkv"], scaling=1.0)

    expected = torch.tensor([[1., 2.], [2., 4.], [5., 10.], [7., 14.],
                             [3., 6.], [4., 8.], [6., 12.], [8., 16.]])
    for rank in ("mp_rank_00", "mp_rank_01"):
        model = torch.load(output_dir / "release" / rank / "model_optim_rng.pt")["model"]
        torch.testing.assert_close(model[layer + ".weight"], expected, rtol=0, atol=0)


def test_split_qkv_merge_interleaves_groups_and_preserves_plain_lora():
    base = {"linear_qkv.weight": torch.ones(8, 2, dtype=torch.bfloat16),
            "linear_proj.weight": torch.ones(1, 2, dtype=torch.bfloat16)}
    adapter = split_adapter("linear_qkv")
    adapter["linear_proj.lora_A.default.weight"] = torch.tensor([[1., 4.]])
    adapter["linear_proj.lora_B.default.weight"] = torch.tensor([[2.]])

    result = lora_merge_to_base(base, adapter, ["linear_qkv", "linear_proj"], 0.5, num_query_groups=2)

    expected = torch.tensor([[1.5, 2], [2, 3], [3.5, 6], [4.5, 8],
                             [2.5, 4], [3, 5], [4, 7], [5, 9]], dtype=torch.bfloat16)
    torch.testing.assert_close(result["linear_qkv.weight"], expected, rtol=0, atol=0)
    torch.testing.assert_close(result["linear_proj.weight"], torch.tensor([[2., 5.]], dtype=torch.bfloat16))


def test_plain_lora_merge_does_not_require_base_config(tmp_path):
    base_dir, lora_dir, output_dir = [tmp_path / name for name in ("base", "lora", "merged")]
    shard = "release/mp_rank_00/model_optim_rng.pt"
    for root, model in (
        (base_dir, {"linear_proj.weight": torch.tensor([[1., 1.]])}),
        (lora_dir, {"linear_proj.lora_A.default.weight": torch.tensor([[1., 4.]]),
                    "linear_proj.lora_B.default.weight": torch.tensor([[2.]])}),
    ):
        path = root / shard
        path.parent.mkdir(parents=True)
        torch.save({"model": model}, path)

    merge_model(base_dir, lora_dir, output_dir, 1, lora_target_modules=["linear_proj"], scaling=0.5)

    model = torch.load(output_dir / shard)["model"]
    torch.testing.assert_close(model["linear_proj.weight"], torch.tensor([[2., 5.]]), rtol=0, atol=0)


def test_export_lora_weights_preserves_shards_for_restricted_loading(tmp_path):
    iteration = tmp_path / "training/iter_0000500"
    output_dir = tmp_path / "weights"
    training = {}
    for index, rank in enumerate(("mp_rank_00_000", "mp_rank_00_001", "mp_rank_01_000", "mp_rank_01_001"), start=1):
        model = {}
        if rank.endswith("_001"):
            model.update(split_adapter("linear_qkv"))
            model["linear_proj.lora_A.default.weight"] = torch.full((1, 2), index, dtype=torch.bfloat16)
            model["linear_proj.lora_B.default.weight"] = torch.ones(1, 1, dtype=torch.bfloat16)
        training[rank] = model
        path = iteration / rank / "model_optim_rng.pt"
        path.parent.mkdir(parents=True)
        torch.save({"model": {**model, "linear_proj.weight": torch.zeros(1, 2)}, "args": Namespace(iteration=500)}, path)

    exporter = Path(__file__).resolve().parents[3] / "examples/qwen3vl/export_lora_weights.py"
    subprocess.run([sys.executable, str(exporter), str(iteration), str(output_dir)], check=True, capture_output=True)

    assert (output_dir / "latest_checkpointed_iteration.txt").read_text() == "release"
    assert output_dir.stat().st_mode & 0o027 == 0
    assert {p.name for p in (output_dir / "release").iterdir()} == set(training)
    for rank, expected in training.items():
        filename = Path(rank) / "model_optim_rng.pt"
        output = output_dir / "release" / filename
        assert output.stat().st_mode & 0o027 == 0
        result = torch.load(output, weights_only=True, map_location="cpu")
        assert set(result) == {"model"}
        torch.testing.assert_close(result["model"], expected, rtol=0, atol=0)
        original = torch.load(iteration / filename, weights_only=False, map_location="cpu")
        assert original["args"].iteration == 500
        assert "linear_proj.weight" in original["model"]


@pytest.mark.parametrize("tp,pp,ep", [(1, 2, 2), (2, 1, 2), (2, 2, 1)])
def test_merge_preserves_checkpoint_shards(tmp_path, tp, pp, ep):
    base_dir, lora_dir, output_dir = [tmp_path / name for name in ("base", "lora", "merged")]
    shards = []
    for t in range(tp):
        for p in range(pp):
            for e in range(ep):
                rank = f"mp_rank_{t:02d}" + (f"_{p:03d}" if pp > 1 else "") + (f"_{e:03d}" if ep > 1 else "")
                shards.append(rank)
                base = {"linear_qkv.weight": torch.full((8, 2), float(len(shards)))}
                for root, model in ((base_dir, base), (lora_dir, split_adapter("linear_qkv"))):
                    shard_path = root / "release" / rank / "model_optim_rng.pt"
                    shard_path.parent.mkdir(parents=True)
                    torch.save({"model": model}, shard_path)

    (base_dir / "config.json").write_text(
        json.dumps({"text_config": {"num_key_value_heads": 2 * tp}}), encoding="utf-8"
    )
    merge_model(base_dir, lora_dir, output_dir, pp, tp, ep, lora_target_modules=["linear_qkv"], scaling=1.0)

    assert (output_dir / "latest_checkpointed_iteration.txt").read_text() == "release"
    assert {p.name for p in (output_dir / "release").iterdir()} == set(shards)
    for value, rank in enumerate(shards, 1):
        model = torch.load(output_dir / "release" / rank / "model_optim_rng.pt")["model"]
        torch.testing.assert_close(model["linear_qkv.weight"] @ torch.tensor([1., 1.]),
                                   torch.tensor([3., 6, 15, 21, 9, 12, 18, 24]) + 2 * value)


def test_incomplete_split_adapter_fails(tmp_path):
    adapter = split_adapter("linear_qkv")
    del adapter["linear_qkv.lora_qkv_B.default.v.weight"]
    for name, state in (("base", {"linear_qkv.weight": torch.zeros(8, 2)}), ("lora", adapter)):
        shard = tmp_path / name / "release/mp_rank_00/model_optim_rng.pt"
        shard.parent.mkdir(parents=True)
        torch.save({"model": state}, shard)

    (tmp_path / "base/config.json").write_text('{"text_config": {"num_key_value_heads": 2}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Missing split-QKV weight"):
        merge_model(tmp_path / "base", tmp_path / "lora", tmp_path / "merged", 1,
                    lora_target_modules=["linear_qkv"], scaling=1.0)
    assert not (tmp_path / "merged/latest_checkpointed_iteration.txt").exists()
