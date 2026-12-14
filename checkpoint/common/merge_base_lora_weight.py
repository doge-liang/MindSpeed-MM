"""
lora模型合并脚本，将基础模型权重和LoRA权重进行合并，生成新的权重文件。

保存lora权重目录:
your_ckpt_path_to_save
├── iter_0005000
│   └── mp_rank_00
│       └── model_optim_rng.pt
└── latest_checkpointed_iteration.txt

原始权重目录:
converted_transformer
├── latest_checkpointed_iteration.txt
└── release
    └── mp_rank_00
        └── model_optim_rng.pt

合并后权重目录:
merge_base_lora_weight
├── latest_checkpointed_iteration.txt
└── release
    └── mp_rank_00
        └── model_optim_rng.pt
"""


import argparse
import json
import os
import stat
from pathlib import Path

import torch

from checkpoint.common.constant import LATEST_TXT, MEGATRON_CKPT_NAME
from checkpoint.common.permissions import set_directory_permissions


def get_latest_iteration(path: Path) -> str:
    """从指定路径读取最新的迭代号."""
    latest_txt = path / LATEST_TXT
    return latest_txt.read_text().strip() if latest_txt.exists() else 'release'


def save_latest_checkpointed_iteration(save_dir: str, iteration: str):
    """保存最新的迭代号到指定目录."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    mode = stat.S_IWUSR | stat.S_IRUSR
    with os.fdopen(os.open(Path(save_dir) / LATEST_TXT, flags, mode), 'w') as fout:
        fout.write(iteration)


def _load_local_query_groups(base_dir: Path, tp_size: int) -> int:
    config_path = base_dir / "config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        num_query_groups = config["text_config"]["num_key_value_heads"]
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Copy the original HF config.json to {base_dir} to merge split-QKV LoRA") from exc
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Expected text_config.num_key_value_heads in {config_path}") from exc
    if type(num_query_groups) is not int or num_query_groups < 1 or num_query_groups % tp_size:
        raise ValueError(
            f"text_config.num_key_value_heads in {config_path} must be a positive multiple of TP size {tp_size}"
        )
    return num_query_groups // tp_size


def _target_lora_weights(state_dict, target_modules):
    return (
        name for name in state_dict
        if ".lora_" in name and name.endswith(".weight") and any(module in name for module in target_modules)
    )


def merge_model(base_dir, lora_dir, save_dir, pp_size, tp_size=1, ep_size=1, *,
                lora_target_modules, scaling, use_npu=False):
    if min(tp_size, pp_size, ep_size) < 1:
        raise ValueError("TP, PP and EP sizes must be positive")
    base_dir = Path(base_dir)
    save_dir = Path(save_dir)
    if save_dir.resolve() in {base_dir.resolve(), Path(lora_dir).resolve()}:
        raise ValueError("Merge output must be separate from both input checkpoints")
    if (save_dir / LATEST_TXT).exists():
        raise FileExistsError(f"Merge output already has a checkpoint: {save_dir}")
    if use_npu:
        import mindspeed.megatron_adaptor  # noqa: F401
        import torch_npu  # noqa: F401
    device = "npu" if use_npu else "cpu"

    # 获取基础模型和LoRA模型的迭代号
    base_iteration = get_latest_iteration(base_dir)
    base_save_dir = base_dir.joinpath(f"iter_{int(base_iteration):07}" if base_iteration != "release" else base_iteration)

    lora_save_dir = Path(lora_dir)
    lora_iteration = get_latest_iteration(lora_save_dir)
    lora_save_dir = lora_save_dir.joinpath(f"iter_{int(lora_iteration):07}" if lora_iteration != "release" else lora_iteration)

    local_groups = None
    for tp_rank in range(tp_size):
        for pp_rank in range(pp_size):
            for ep_rank in range(ep_size):
                rank = f"mp_rank_{tp_rank:02d}"
                if pp_size > 1:
                    rank += f"_{pp_rank:03d}"
                if ep_size > 1:
                    rank += f"_{ep_rank:03d}"
                shard = Path(rank) / MEGATRON_CKPT_NAME
                print(f"Merging base and LoRA weights in {rank}...")
                base = torch.load(base_save_dir / shard, map_location=device, weights_only=True)["model"]
                lora = torch.load(lora_save_dir / shard, map_location=device, weights_only=True)["model"]
                if local_groups is None and any(
                    ".lora_qkv_" in name for name in _target_lora_weights(lora, lora_target_modules)
                ):
                    local_groups = _load_local_query_groups(base_dir, tp_size)
                merged = lora_merge_to_base(base, lora, lora_target_modules, scaling, local_groups)
                output = save_dir / "release" / shard
                output.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model": merged}, output)
                del base, lora, merged
                if use_npu:
                    torch.npu.empty_cache()
    save_latest_checkpointed_iteration(save_dir, "release")


@torch.no_grad()
def lora_merge_to_base(base_state_dict, lora_state_dict, lora_target_modules, scaling, num_query_groups=None):
    """Merge adapter weights in place. num_query_groups is local to this TP shard."""
    target_weights = list(_target_lora_weights(lora_state_dict, lora_target_modules))
    target_layers = {name.split(".lora_", 1)[0] for name in target_weights}
    split_layers = {
        name.split(".lora_qkv_", 1)[0]
        for name in target_weights if ".lora_qkv_" in name
    }
    for layer in target_layers:
        if layer in split_layers:
            if num_query_groups is None or num_query_groups < 1:
                raise ValueError("Split-QKV merge requires a positive num_query_groups")
            weight = base_state_dict[layer + ".weight"]
            deltas = []
            for proj in ("q", "k", "v"):
                a_key = f"{layer}.lora_qkv_A.default.{proj}.weight"
                b_key = f"{layer}.lora_qkv_B.default.{proj}.weight"
                a = lora_state_dict.get(a_key)
                b = lora_state_dict.get(b_key)
                if a is None or b is None:
                    raise ValueError(f"Missing split-QKV weight: {a_key if a is None else b_key}")
                if (a.ndim != 2 or b.ndim != 2 or a.shape[1] != weight.shape[1]
                        or a.shape[0] != b.shape[1] or b.shape[0] < num_query_groups
                        or b.shape[0] % num_query_groups):
                    raise ValueError(f"Invalid split-QKV shapes for {layer}.{proj}: {a.shape}, {b.shape}")
                deltas.append((b @ a).reshape(num_query_groups, -1, a.shape[1]))
            if deltas[1].shape != deltas[2].shape or sum(d.numel() for d in deltas) != weight.numel():
                raise ValueError(f"Split-QKV delta dimensions do not match {layer}.weight")
            # Megatron packs Q, K and V together within each query group.
            weight.add_(torch.cat(deltas, dim=1).reshape_as(weight), alpha=scaling)
        else:
            a = lora_state_dict.get(layer + ".lora_A.default.weight")
            b = lora_state_dict.get(layer + ".lora_B.default.weight")
            if a is not None and b is not None:
                weight = base_state_dict[layer + ".weight"]
                if weight.dtype == a.dtype == b.dtype:
                    weight.addmm_(b, a, alpha=scaling)
                else:
                    weight.add_(b @ a, alpha=scaling)
    return base_state_dict


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_save_dir", type=str, default="./your_converted_ckpt_dir/", help="Source path of checkpoint")
    parser.add_argument("--lora_save_dir", type=str, default="./your_lora_ckpt_path_to_save/", help="Source path of checkpoint")
    parser.add_argument("--merge_save_dir", type=str, default="./your_ckpt_path_to_merge_saved/", help="The path where the base and LoRA weights are merged and saved")
    parser.add_argument("--lora_target_modules", type=str, nargs='+', required=True, help="The lora target modules")
    parser.add_argument("--lora_alpha", type=int, default=16, help="The lora_alpha config value")
    parser.add_argument("--lora_r", type=int, default=8, help="The lora_r config value")
    parser.add_argument("--pp_size", type=int, default=1, help="Pipeline parallel model split sizes")
    parser.add_argument("--tp_size", type=int, default=1, help="Tensor model parallel world size")
    parser.add_argument("--ep_size", type=int, default=1, help="Expert model parallel world size")

    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = get_args()

    merge_model(args.base_save_dir, args.lora_save_dir, args.merge_save_dir,
                args.pp_size, args.tp_size, args.ep_size,
                lora_target_modules=args.lora_target_modules, scaling=args.lora_alpha / args.lora_r,
                use_npu=True)
    set_directory_permissions(Path(args.merge_save_dir))
    print('Finished!')
