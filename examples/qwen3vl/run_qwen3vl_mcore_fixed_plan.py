#!/usr/bin/env python3
"""Replay Qwen3-VL MCore training with a fixed global-batch plan."""

from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
from runpy import run_path
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


@dataclass(frozen=True)
class FixedBatchPlan:
    metadata: dict
    global_batches: tuple[tuple[int, ...], ...]

    @classmethod
    def load(cls, plan_path):
        records = [
            json.loads(line)
            for line in Path(plan_path).read_text(encoding="utf-8").splitlines()
            if line
        ]
        if not records or "metadata" not in records[0]:
            raise ValueError("fixed batch plan must start with metadata")
        global_batches = tuple(
            tuple(record["sample_ids"]) for record in records[1:]
        )
        return cls(records[0]["metadata"], global_batches)

    @property
    def global_batch_size(self):
        return self.metadata["global_batch_size"]

    @property
    def source_samples(self):
        return self.metadata["source_samples"]


def install_fixed_batch_replay(plan_path):
    """Configure the dataloader to replay the fixed global-batch plan."""
    # Match pretrain_vlm.py's import order so MindSpeed patches Megatron before
    # this helper imports megatron.training.
    import mindspeed.megatron_adaptor  # noqa: F401
    from torch.utils.data import DataLoader, Sampler
    from megatron.training import get_args, print_rank_0

    import mindspeed_mm.data as mm_data
    from mindspeed_mm.data.data_utils.utils import get_seed_worker
    from mindspeed_mm.data.dataloader.data_collator import DATA_COLLATOR

    plan = FixedBatchPlan.load(plan_path)
    original_build_dataset = mm_data.build_mm_dataset
    original_prepare = mm_data.prepare_sampler_dataloader
    train_dataset = valid_dataset = None

    def build_mm_dataset(dataset_param):
        nonlocal train_dataset, valid_dataset
        datasets = original_build_dataset(dataset_param)
        if isinstance(datasets, tuple) and len(datasets) == 2:
            train_dataset, valid_dataset = datasets
        else:
            train_dataset, valid_dataset = datasets, None
        return datasets

    class FixedGlobalBatchSampler(Sampler):
        def __init__(
            self,
            dataset,
            batch_size,
            num_replicas,
            rank,
            consumed_samples,
        ):
            gradient_accumulation_steps = get_args().global_batch_size // (
                batch_size * num_replicas
            )
            expected_gbs = batch_size * num_replicas * gradient_accumulation_steps
            if plan.global_batch_size != expected_gbs:
                raise ValueError(
                    f"plan GBS={plan.global_batch_size}, expected {expected_gbs}"
                )
            if plan.source_samples != len(dataset):
                raise ValueError(
                    f"plan source size {plan.source_samples} does not match "
                    f"dataset size {len(dataset)}"
                )
            if consumed_samples % plan.global_batch_size:
                raise ValueError("consumed_samples must align to a global batch")
            self.batch_size = batch_size
            self.rank = rank
            self.local_samples = batch_size * gradient_accumulation_steps
            self.start_step = consumed_samples // plan.global_batch_size

        def __iter__(self):
            for global_batch in plan.global_batches[self.start_step:]:
                if len(global_batch) != plan.global_batch_size:
                    raise ValueError("fixed batch plan contains a malformed batch")
                start = self.rank * self.local_samples
                local_batch = global_batch[start : start + self.local_samples]
                for offset in range(0, self.local_samples, self.batch_size):
                    yield local_batch[offset : offset + self.batch_size]

        def __len__(self):
            remaining_steps = len(plan.global_batches) - self.start_step
            return remaining_steps * (self.local_samples // self.batch_size)

    def prepare_sampler_dataloader(dataset, *args, **kwargs):
        if valid_dataset is not None and dataset is valid_dataset:
            return original_prepare(dataset, *args, **kwargs)
        if train_dataset is None or dataset is not train_dataset:
            raise ValueError("fixed batch replay requires the original training dataset")

        batch_size = kwargs.get("batch_size", 1)
        process_group = kwargs["process_group"]
        collate_param = dict(kwargs.get("collate_param") or {})
        if "model_name" not in collate_param:
            raise ValueError("collate_param with model_name must be provided")
        collate_type = collate_param.pop("model_name")
        collate_fn = DATA_COLLATOR[collate_type](
            **collate_param,
            dataset_param=kwargs.get("dataset_param"),
        )
        batch_sampler = FixedGlobalBatchSampler(
            dataset,
            batch_size=batch_size,
            num_replicas=process_group.size(),
            rank=process_group.rank(),
            consumed_samples=kwargs.get("consumed_samples", 0),
        )
        print_rank_0(
            f"[FixedPlan] replaying {len(plan.global_batches)} fixed global batches "
            f"from {plan_path}"
        )
        num_workers = kwargs.get("num_workers", 0)
        persistent_workers = kwargs.get("persistent_workers")
        if persistent_workers is None:
            persistent_workers = num_workers > 0
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            collate_fn=collate_fn,
            worker_init_fn=get_seed_worker(kwargs.get("seed", 1024)),
            pin_memory=kwargs.get("pin_memory", False),
            num_workers=num_workers,
            prefetch_factor=kwargs.get("prefetch_factor"),
            persistent_workers=persistent_workers,
            generator=kwargs.get("generator"),
        )

    mm_data.build_mm_dataset = build_mm_dataset
    mm_data.prepare_sampler_dataloader = prepare_sampler_dataloader


def main():
    if len(sys.argv) != 3:
        raise SystemExit(
            "usage: run_qwen3vl_mcore_fixed_plan.py CONFIG.yaml PLAN.jsonl"
        )
    config_path, plan_path = sys.argv[1:]

    sys.argv = [sys.argv[0], config_path]
    loader_path = REPO_ROOT / "mindspeed_mm/configs/read_yaml_config.py"
    loader_spec = importlib.util.spec_from_file_location("config_loader", loader_path)
    loader_spec.loader.exec_module(importlib.util.module_from_spec(loader_spec))
    install_fixed_batch_replay(plan_path)
    run_path(str(REPO_ROOT / "pretrain_vlm.py"), run_name="__main__")


if __name__ == "__main__":
    main()
