"""Compare native DHP optimizer windows with dense, unsharded token means."""

import argparse
from contextlib import ExitStack
from datetime import timedelta
import os
from types import SimpleNamespace as NS
from typing import NamedTuple
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.nn import functional as F

from dhp_cost_fixture import router_config
from dhp_fsdp2_smoke import IGNORE_INDEX, LEARNING_RATE, TinyLanguageModel, VOCAB_SIZE, WORLD_SIZE


class Output(NamedTuple):
    logits: torch.Tensor


class RoutedModel(TinyLanguageModel):
    def forward(self, input_ids, dhp_context, use_cache=False):
        from mindspeed_mm.fsdp.distributed.context_parallel.dhp_runtime import zigzag_indices

        self.rank_groups.append(tuple(dhp_context.ranks))
        if dhp_context.rank == 0:
            lo, hi = input_ids[0, :2].tolist()
            self.owned_ids.append(lo + hi * VOCAB_SIZE)
        n = input_ids.shape[1]
        positions = zigzag_indices(n, dhp_context, input_ids.device)
        local_tokens = input_ids[0].index_select(0, positions)
        return Output(super().forward(local_tokens, positions, n, dhp_context).unsqueeze(0))


def microbatch(number, sample_count, device, all_ignored=False):
    lengths = (8, 8) if number % 2 == 0 else (12, 4)
    if sample_count == 4:
        lengths = (4, 5, 6, 7)
    ids = torch.zeros((sample_count, max(lengths)), device=device, dtype=torch.long)
    labels = torch.full_like(ids, IGNORE_INDEX)
    mask = torch.zeros_like(ids)
    for index, n in enumerate(lengths):
        sample_id = number * sample_count + index
        tokens = (torch.arange(n, device=device) * 7 + sample_id * 3) % VOCAB_SIZE
        tokens[0], tokens[1] = sample_id % VOCAB_SIZE, sample_id // VOCAB_SIZE
        ids[index, :n], mask[index, :n] = tokens, 1
        if not all_ignored:
            labels[index, :n] = tokens
            if number % 2 == 0:
                # Only absolute query 2 of the first sample is supervised.
                # With CP2 its owner is rank 1. Rank 0 must still do backward.
                labels[index].fill_(IGNORE_INDEX)
                if index == 0:
                    labels[index, 3] = tokens[3]
    return dict(input_ids=ids, labels=labels, attention_mask=mask,
                sample_ids=torch.arange(number * sample_count, (number + 1) * sample_count, device=device))


def training_args(ga, samples, steps):
    return NS(
        features=NS(dhp=router_config(samples, enabled=True),
                    enable_chunk_loss=False, enable_dynamic_chunk_loss=False, enable_activation_offload=False,
                    recompute_plan=NS(apply_modules=[]), loss_cfg=NS(router_aux_loss_coef=0)),
        model=NS(model_id="qwen3_vl", mtp_num_layers=0), data=None,
        parallel=NS(fsdp_plan=NS(param_dtype=None, cpu_offload=False, pregather=False)),
        tools=NS(metrics=NS(token_stats=False, token_stats_per_rank=False, grad_norm_per_layer=False)),
        training=NS(gradient_accumulation_steps=ga, train_epochs=None, train_iters=steps, val_interval=0,
                    save=None, load=None, manual_gc_interval=0, clip_grad=0, clip_grad_foreach=False,
                    log_interval=1, lora=NS(enable=False)),
    )


def dense_window(model, optimizer, batches):
    """Differentiate the sum of per-sequence CE using one full-window denominator."""
    count = sum((b["labels"][:, 1:] != IGNORE_INDEX).sum().item() for b in batches)
    total = 0.0
    for batch in batches:
        for ids, labels, mask in zip(batch["input_ids"], batch["labels"], batch["attention_mask"]):
            n = int(mask.sum())
            positions = torch.arange(n, device=ids.device)
            logits = model(ids[:n], positions, n)
            loss = F.cross_entropy(logits[:-1].float(), labels[1:n], reduction="sum", ignore_index=IGNORE_INDEX)
            (loss / count).backward()
            total += loss.detach().item()
    grads = {k: v.grad.clone() for k, v in model.named_parameters()}
    optimizer.step()
    optimizer.zero_grad()
    return total / count, grads, {k: v.detach().clone() for k, v in model.named_parameters()}


def check(device, ga, samples, steps):
    from mindspeed_mm.fsdp.train import train_engine
    from mindspeed_mm.fsdp.train.trainer import Trainer
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    args = training_args(ga, samples, steps)
    # Exercise the real Trainer constructor's DHP validation and GBS derivation.
    class Configured(Exception):
        pass

    with patch.object(Trainer, "initialize", side_effect=Configured):
        try:
            Trainer(args, dataloader_provider=lambda unused: [])
        except Configured:
            pass
    assert args.training.global_batch_size == ga * samples

    torch.manual_seed(2026)
    model = RoutedModel(False).to(device)
    model.owned_ids, model.rank_groups = [], []
    reference = TinyLanguageModel(False).to(device)
    reference.load_state_dict(model.state_dict())
    mesh = init_device_mesh(device.type, (WORLD_SIZE,))
    fully_shard(model.attention, mesh=mesh)
    fully_shard(model, mesh=mesh)
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, foreach=False, fused=False)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.)
    ref_optimizer = torch.optim.SGD(reference.parameters(), lr=LEARNING_RATE, foreach=False, fused=False)
    batches = [microbatch(i, samples, device, all_ignored=(ga == 2 and i == 2)) for i in range(steps * ga)]
    expected = [dense_window(reference, ref_optimizer, batches[i:i + ga]) for i in range(0, len(batches), ga)]
    updates = []
    rtol, atol = (0.035, 0.002) if device.type == "npu" else (0.0003, 0.00003)

    def compare_grads(*unused):
        # Check ownership at the optimizer boundary so a sample leaking into the
        # following GBS cannot be hidden by a correct total over both updates.
        owned = [None] * WORLD_SIZE
        dist.all_gather_object(owned, model.owned_ids)
        first = len(updates) * ga * samples
        assert sorted(sample for group in owned for sample in group) == list(range(first, first + ga * samples))
        model.owned_ids.clear()
        grads = expected[len(updates)][1]
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter.grad.full_tensor(), grads[name], rtol=rtol, atol=atol)

    def compare_update(*unused):
        weights = expected[len(updates)][2]
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter.full_tensor(), weights[name], rtol=0, atol=atol * LEARNING_RATE)
        updates.append(True)

    optimizer.register_step_pre_hook(compare_grads)
    optimizer.register_step_post_hook(compare_update)
    ps = NS(fully_shard_parallel_size=WORLD_SIZE, tensor_parallel_size=1, expert_parallel_size=1,
            get_dp_group_size=lambda: WORLD_SIZE, is_cp_enable=lambda: False)
    with ExitStack() as stack:
        stack.enter_context(patch.object(train_engine, "get_parallel_state", return_value=ps))
        # All batches are already on the test device; disable accelerator-only timing and telemetry.
        stack.enter_context(patch.object(train_engine, "move_to_device", side_effect=lambda b, dtype: b))
        stack.enter_context(patch.object(train_engine, "get_time", return_value=0.))
        stack.enter_context(patch.object(train_engine, "clip_grad_norm", return_value=0.))
        stack.enter_context(patch.object(train_engine, "report_memory"))
        stack.enter_context(patch.object(train_engine, "prime_cpu_affinity_binding"))
        engine = train_engine.TrainEngine(args, batches, model, optimizer, scheduler, checkpointer=object())
        if ga == 2:
            for invalid, message in [
                (batches[:1] if dist.get_rank() == 1 else batches[:2], "ended before a complete optimizer step"),
                ([dict(b, labels=torch.full_like(b["labels"], IGNORE_INDEX)) for b in batches[:2]],
                 "no supervised targets"),
            ]:
                iterator, _, _ = train_engine.build_iterations(iter(invalid))
                try:
                    engine.train_step(iterator)
                except ValueError as error:
                    assert message in str(error), error
                else:
                    raise AssertionError("All ranks must reject invalid optimizer windows")
                assert not model.rank_groups and all(p.grad is None for p in model.parameters())
        with patch.object(engine, "training_log") as logs:
            engine.train()
    assert len(updates) == scheduler.last_epoch == engine.iteration == steps
    assert engine.consumed_train_samples == len(batches) * samples
    assert logs.call_count == steps
    for call, (loss, _, _) in zip(logs.call_args_list, expected, strict=True):
        values = call.args[4]
        torch.testing.assert_close(values["loss"], loss, rtol=rtol, atol=atol)
        assert values["loss"] == values["total loss"]
    if ga == 2:
        rank = dist.get_rank()
        balanced = (0, 1) if rank < 2 else (2, 3)
        skewed = (0, 1, 2) if rank < 3 else (3,)
        assert model.rank_groups == [balanced, skewed] * steps
    if dist.get_rank() == 0:
        print(f"PASS: native DHP TrainEngine, GA={ga}, GBS={ga * samples}, optimizer steps={steps}, "
              f"unique samples={len(batches) * samples}; loss, gradients and parameters match dense reference", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "npu"), default="npu")
    parser.add_argument("--gbs-512", action="store_true")
    options = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", 0)) != WORLD_SIZE:
        parser.error("Launch with four workers")
    device = torch.device("cpu")
    if options.device == "npu":
        import torch_npu

        device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
        torch.npu.set_device(device)
    torch.set_num_threads(1)
    dist.init_process_group("hccl" if device.type == "npu" else "gloo", timeout=timedelta(minutes=5))
    try:
        if options.gbs_512:
            check(device, 128, 4, 1)
        else:
            check(device, 1, 2, 1)
            check(device, 2, 2, 2)
    finally:
        dist.destroy_process_group()
