import sys
from types import ModuleType

import pytest
import torch

from checkpoint.vlm_model.converters.qwen3vl_megatron import qwen3_vl_tp_patterns
from checkpoint.vlm_model.hf_to_mm import (
    merge_local_experts_for_grouped_gemm, split_by_ep, split_by_tp,
)
from checkpoint.vlm_model.mm_to_hf import load_from_mm, merge_by_tp
from checkpoint.vlm_model.operator import ExpertSplitOp


@pytest.mark.parametrize("tp,pp,ep", [(1, 2, 2), (2, 1, 2), (2, 2, 1)])
def test_grouped_expert_checkpoint_round_trip(tmp_path, monkeypatch, tp, pp, ep):
    # The fixture only saves CPU tensors; loading them requires no Ascend patches.
    adaptor = ModuleType("mindspeed.megatron_adaptor")
    mindspeed = ModuleType("mindspeed")
    mindspeed.megatron_adaptor = adaptor
    monkeypatch.setitem(sys.modules, "mindspeed", mindspeed)
    monkeypatch.setitem(sys.modules, "mindspeed.megatron_adaptor", adaptor)
    num_experts = 4
    original = {}
    ops = []
    for layer in range(pp):
        for hf_name, fc, shape in (("gate_up_proj", 1, (4, 3, 8)), ("down_proj", 2, (4, 4, 3))):
            hf_key = f"model.language_model.layers.{layer}.mlp.experts.{hf_name}"
            original[hf_key] = torch.arange(torch.Size(shape).numel()).float().reshape(shape) + 200 * layer
            ops.append(ExpertSplitOp(
                raw_name=hf_key,
                new_name=rf"text_decoder.decoder.layers.{layer}.mlp.experts.local_experts.(\d+).linear_fc{fc}.weight",
                num_experts=num_experts,
            ))
    state = {key: tensor.clone() for key, tensor in original.items()}
    for op in ops:
        op.apply(state)

    for stage in range(pp):
        prefix = f"text_decoder.decoder.layers.{stage}."
        stage_state = {key.replace(prefix, "text_decoder.decoder.layers.0.", 1): value
                       for key, value in state.items() if key.startswith(prefix)}
        for ep_rank, ep_shard in enumerate(split_by_ep(stage_state, ep, num_experts)):
            for tp_rank, tp_shard in enumerate(split_by_tp(ep_shard, qwen3_vl_tp_patterns, tp_size=tp)):
                merge_local_experts_for_grouped_gemm(tp_shard)
                rank = f"mp_rank_{tp_rank:02d}" + (f"_{stage:03d}" if pp > 1 else "")
                rank += f"_{ep_rank:03d}" if ep > 1 else ""
                path = tmp_path / "release" / rank / "model_optim_rng.pt"
                path.parent.mkdir(parents=True)
                torch.save({"model": tp_shard}, path)
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("release")

    shards = load_from_mm(tmp_path, [0] * pp, [1] * pp, tp, ep_size=ep, num_experts=num_experts)
    restored = merge_by_tp(shards, qwen3_vl_tp_patterns, tp_size=tp)
    for op in ops:
        op.revert(restored)
    assert restored.keys() == original.keys()
    for key in original:
        torch.testing.assert_close(restored[key], original[key], rtol=0, atol=0)
