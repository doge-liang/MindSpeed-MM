"""Export LoRA tensors from a trusted Qwen3-VL Megatron training checkpoint."""

import argparse
import os
from pathlib import Path

import torch


def export_lora_weights(iteration_dir: Path, output_dir: Path) -> None:
    ranks = sorted(rank for rank in iteration_dir.glob("mp_rank_*") if rank.is_dir())
    if not ranks:
        raise ValueError(f"No Megatron rank directories found in {iteration_dir}")

    output_dir.mkdir(parents=True)
    total_weights = 0
    for rank in ranks:
        shard = rank / "model_optim_rng.pt"
        model = torch.load(shard, map_location="cpu", weights_only=False)["model"]
        weights = {
            name: tensor.detach().cpu()
            for name, tensor in model.items()
            if ".lora_" in name and name.endswith(".weight")
        }
        output = output_dir / "release" / rank.name / shard.name
        output.parent.mkdir(parents=True)
        torch.save({"model": weights}, output)
        exported = torch.load(output, map_location="cpu", weights_only=True)
        torch.testing.assert_close(exported["model"], weights, rtol=0, atol=0)
        total_weights += len(weights)
        print(f"{rank.name}: verified {len(weights)} tensors")

    if total_weights == 0:
        raise ValueError(f"No LoRA weights found in {iteration_dir}")
    (output_dir / "latest_checkpointed_iteration.txt").write_text("release", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("iteration_dir", type=Path, help="Iteration directory from a trusted training run")
    parser.add_argument("output_dir", type=Path, help="New directory for the exported adapter")
    args = parser.parse_args()
    current_umask = os.umask(0o027)
    os.umask(current_umask | 0o027)
    export_lora_weights(args.iteration_dir, args.output_dir)


if __name__ == "__main__":
    main()
