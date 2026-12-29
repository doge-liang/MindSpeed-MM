"""Four-rank synthetic FSDP2/DHP smoke test.

Run from the MindSpeed-MM root in an Ascend training environment:

    NON_MEGATRON=true PYTHONPATH=. torchrun --standalone --nproc-per-node=4 \
        tests/ut_fsdp/distributed/dhp_fsdp2_smoke.py

Use --device cpu with a PyTorch build that supports FSDP2 on CPU to run the
same fixture with a differentiable Gloo K/V gather in place of the NPU ring.
Use --direct-ring on NPU to diagnose the low-level Ring kernel separately.
This tests a small text-only model and single-sequence attention per CP group.
"""

import argparse
from copy import deepcopy
from datetime import timedelta
from itertools import accumulate
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F


WORLD_SIZE = 4
HEADS = 2
HEAD_DIM = 64
HIDDEN = HEADS * HEAD_DIM
VOCAB_SIZE = 32
IGNORE_INDEX = -100
LEARNING_RATE = 0.05
CASES = (
    ((2, 1, 1), (12, 7, 5)),
    ((1, 1, 2), (6, 9, 16)),
)


class GlooGatherKV(torch.autograd.Function):
    """Gather subgroup K/V and sum each source rank's gradient in that subgroup."""

    @staticmethod
    def forward(ctx, local_kv, context):
        ctx.group = context.group
        ctx.local_rank = context.rank
        gathered = [torch.empty_like(local_kv) for _ in context.ranks]
        dist.all_gather(gathered, local_kv, group=context.group)
        return torch.stack(gathered)

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous().clone()
        dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=ctx.group)
        return grad[ctx.local_rank], None


def dense_attention(query, key, value, query_positions, key_positions):
    """Dense causal oracle in absolute token order."""
    query, key, value_fp32 = (tensor.transpose(0, 1).float() for tensor in (query, key, value))
    scores = (query @ key.transpose(-1, -2)) * HEAD_DIM**-0.5
    causal_mask = key_positions[None, :] > query_positions[:, None]
    scores = scores.masked_fill(causal_mask, float("-inf"))
    return (scores.softmax(dim=-1) @ value_fp32).transpose(0, 1).to(value.dtype)


class TinyAttention(nn.Module):
    def __init__(self, direct_ring):
        super().__init__()
        self.direct_ring = direct_ring
        self.config = SimpleNamespace(_attn_implementation="flash_attention_2")
        self.qkv = nn.Linear(HIDDEN, HIDDEN * 3, bias=False)
        self.output = nn.Linear(HIDDEN, HIDDEN, bias=False)

    def forward(self, hidden, positions, sequence_length, context):
        qkv = self.qkv(hidden).reshape(-1, 3, HEADS, HEAD_DIM)
        if hidden.device.type == "npu":
            qkv = qkv.to(torch.bfloat16)
        query, key, value = qkv.unbind(dim=1)

        if context is None:
            attended = dense_attention(query, key, value, positions, positions)
        elif hidden.device.type == "npu" and not self.direct_ring:
            from mindspeed_mm.fsdp.ops.flash_attn.flash_attn import flash_attention_forward

            q, k, v = (tensor.transpose(0, 1).unsqueeze(0).contiguous() for tensor in (query, key, value))
            attended, _ = flash_attention_forward(
                self,
                q,
                k,
                v,
                attention_mask=None,
                scaling=HEAD_DIM**-0.5,
                input_layout="BNSD",
                ring_in_bnsd=True,
                is_causal=True,
                dhp_context=context,
            )
        elif context.size == 1:
            attended = dense_attention(query, key, value, positions, positions)
        elif hidden.device.type == "npu":
            from mindspeed_mm.fsdp.distributed.context_parallel.ring_context_parallel.ring_context_parallel import (
                ringattn_context_parallel,
            )

            cp_params = {
                "causal": True,
                "cp_group": context.group,
                "cp_size": context.size,
                "rank": context.rank,
                "cp_global_ranks": list(context.ranks),
                "megatron_cp_in_bnsd": True,
            }
            q, k, v = (tensor.reshape(-1, 1, HIDDEN).contiguous() for tensor in (query, key, value))
            attended = ringattn_context_parallel(q, k, v, HEADS, cp_params, softmax_scale=HEAD_DIM**-0.5)
        else:
            gathered = GlooGatherKV.apply(torch.stack((key, value)), context)
            gathered_kv = torch.cat(gathered.unbind(0), dim=1)
            chunks = torch.arange(sequence_length, device=hidden.device).view(2 * context.size, -1)
            gathered_positions = torch.stack((chunks[:context.size], chunks.flip(0)[:context.size]), dim=1)
            natural_order = gathered_positions.flatten().argsort()
            key, value = gathered_kv.index_select(1, natural_order)
            key_positions = torch.arange(sequence_length, device=hidden.device)
            attended = dense_attention(query, key, value, positions, key_positions)

        return self.output(attended.reshape(-1, HIDDEN).to(hidden.dtype))


class TinyLanguageModel(nn.Module):
    def __init__(self, direct_ring):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, HIDDEN)
        self.attention = TinyAttention(direct_ring)
        self.lm_head = nn.Linear(HIDDEN, VOCAB_SIZE, bias=False)

    def forward(self, tokens, positions, sequence_length, context=None):
        hidden = self.embedding(tokens)
        hidden = hidden + self.attention(hidden, positions, sequence_length, context)
        return self.lm_head(hidden)


def make_samples(device):
    batches = []
    for step, (_, lengths) in enumerate(CASES):
        samples = []
        for index, length in enumerate(lengths):
            tokens = (torch.arange(length, device=device) * 7 + step * 3 + index * 5) % VOCAB_SIZE
            labels = torch.full_like(tokens, IGNORE_INDEX)
            labels[:-1] = tokens[1:]
            if step == 0 and index == 0:
                # Rank 0 owns first/last chunks of this CP2 sample and gets no labels.
                labels[:3] = IGNORE_INDEX
                labels[-3:] = IGNORE_INDEX
            samples.append((tokens, labels))
        batches.append(samples)
    return batches


def train_and_compare(device, rank, direct_ring):
    if device.type == "npu":
        # Importing the native package registers its NPU FSDP2 adapter.
        from mindspeed_mm.fsdp.distributed.context_parallel.dhp_runtime import DHPGroupRegistry, zigzag_indices
    else:
        from pathlib import Path
        from dhp_text_router_smoke import load_source

        runtime = load_source(
            "dhp_runtime_cpu",
            Path(__file__).resolve().parents[3] / "mindspeed_mm/fsdp/distributed/context_parallel/dhp_runtime.py",
        )
        DHPGroupRegistry, zigzag_indices = runtime.DHPGroupRegistry, runtime.zigzag_indices
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    registry = DHPGroupRegistry()
    for layout, _ in CASES:
        registry.for_layout(layout, allow_create=True)
    mesh = init_device_mesh(device.type, (WORLD_SIZE,))
    torch.manual_seed(2026)
    model = TinyLanguageModel(direct_ring).to(device)
    reference = deepcopy(model)
    initial_parameters = {name: param.detach().clone() for name, param in reference.named_parameters()}
    fully_shard(model.attention, mesh=mesh)
    fully_shard(model, mesh=mesh)
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=LEARNING_RATE)
    batches = make_samples(device)

    local_batches = []
    local_tokens = torch.zeros((), dtype=torch.long, device=device)
    expected_tokens = sum(int(labels.ne(IGNORE_INDEX).sum()) for batch in batches for _, labels in batch)
    for (layout, _), samples in zip(CASES, batches, strict=True):
        context = registry.for_layout(layout, allow_create=False)
        group_index = next(index for index, end in enumerate(accumulate(layout)) if rank < end)
        start = sum(layout[:group_index])
        assert tuple(context.ranks) == tuple(range(start, start + layout[group_index]))
        tokens, labels = samples[group_index]
        positions = zigzag_indices(tokens.numel(), context, device=device)
        local_labels = labels.index_select(0, positions)
        local_tokens += local_labels.ne(IGNORE_INDEX).sum()
        local_batches.append((context, tokens, local_labels, positions, group_index))

    assert rank != 0 or not bool(local_batches[0][2].ne(IGNORE_INDEX).any())
    dist.all_reduce(local_tokens, op=dist.ReduceOp.SUM)
    assert local_tokens.item() == expected_tokens

    rtol, grad_atol = (0.035, 0.002) if device.type == "npu" else (0.0003, 0.00003)
    absolute_tolerances = {
        "logits": 0.006 if device.type == "npu" else grad_atol,
        "loss": 0.002 if device.type == "npu" else grad_atol,
        "gradient": grad_atol,
        "parameter update": grad_atol * LEARNING_RATE,
    }
    failures = []
    errors = dict.fromkeys(absolute_tolerances, 0.0)

    def compare(kind, name, actual, expected):
        actual, expected = actual.detach().float(), expected.detach().float()
        errors[kind] = max(errors[kind], (actual - expected).abs().max().item())
        try:
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=absolute_tolerances[kind])
        except AssertionError as error:
            failures.append(f"{kind} {name}: {error}")

    loss_sum = torch.zeros((), device=device)
    reference_loss_sum = torch.zeros((), device=device)
    for step, (context, tokens, labels, positions, group_index) in enumerate(local_batches):
        model.set_is_last_backward(step == len(local_batches) - 1)
        logits = model(tokens.index_select(0, positions), positions, tokens.numel(), context=context)
        local_loss = F.cross_entropy(logits, labels, reduction="sum", ignore_index=IGNORE_INDEX)
        loss_sum += local_loss.detach()
        # Each valid token is owned by one rank. FSDP averages over the fixed mesh.
        (local_loss * WORLD_SIZE / local_tokens).backward()

        for index, (full_tokens, full_labels) in enumerate(batches[step]):
            all_positions = torch.arange(full_tokens.numel(), device=device)
            reference_logits = reference(full_tokens, all_positions, full_tokens.numel())
            if index == group_index:
                compare("logits", f"microbatch {step}", logits, reference_logits.index_select(0, positions))
            reference_loss = F.cross_entropy(reference_logits, full_labels, reduction="sum", ignore_index=IGNORE_INDEX)
            reference_loss_sum += reference_loss.detach()
            (reference_loss / expected_tokens).backward()

    dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
    compare("loss", "optimizer window", loss_sum / local_tokens, reference_loss_sum / expected_tokens)
    for (name, param), (reference_name, reference_param) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert name == reference_name
        compare("gradient", name, param.grad.full_tensor(), reference_param.grad)

    optimizer.step()
    reference_optimizer.step()
    for (name, param), (reference_name, reference_param) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert name == reference_name
        initial = initial_parameters[name]
        compare("parameter update", name, param.full_tensor() - initial, reference_param - initial)

    error_values = torch.tensor(list(errors.values()), device=device)
    dist.all_reduce(error_values, op=dist.ReduceOp.MAX)
    failure_flag = torch.tensor(bool(failures), device=device, dtype=torch.int32)
    dist.all_reduce(failure_flag, op=dist.ReduceOp.MAX)
    if failures:
        print(f"Rank {rank} validation failures:\n" + "\n".join(failures), flush=True)
    if failure_flag.item():
        raise AssertionError("Synthetic FSDP2/DHP smoke failed on at least one rank")
    if rank == 0:
        if device.type == "cpu":
            engine = "Gloo K/V gather (Ring kernel not run)"
        elif direct_ring:
            engine = "native Ascend Ring kernel (direct)"
        else:
            engine = "native Ascend Ring/local FlashAttention dispatch"
        maxima = ", ".join(f"{name}={error:.3g}" for name, error in zip(errors, error_values.tolist(), strict=True))
        print(f"PASS: synthetic single-sequence FSDP2/DHP; {engine}; layouts 2+1+1 → 1+1+2", flush=True)
        print(f"Unique valid tokens: {expected_tokens}; max absolute errors: {maxima}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("npu", "cpu"), default="npu")
    parser.add_argument("--direct-ring", action="store_true")
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", "0")) != WORLD_SIZE:
        parser.error("launch this smoke test with torchrun and exactly four ranks")
    if os.environ.get("NON_MEGATRON", "true") != "true":
        parser.error("this smoke test requires the native NON_MEGATRON=true path")
    if args.device == "cpu" and args.direct_ring:
        parser.error("--direct-ring requires the Ascend NPU backend")
    os.environ["NON_MEGATRON"] = "true"

    local_rank = int(os.environ["LOCAL_RANK"])
    if args.device == "npu":
        import torch_npu  # noqa: F401 - register the NPU device and HCCL backend

        torch.npu.set_device(local_rank)
        device = torch.device("npu", local_rank)
        backend = "hccl"
    else:
        torch.set_num_threads(1)
        device = torch.device("cpu")
        backend = "gloo"
    dist.init_process_group(backend, timeout=timedelta(minutes=3))
    try:
        train_and_compare(device, dist.get_rank(), args.direct_ring)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
