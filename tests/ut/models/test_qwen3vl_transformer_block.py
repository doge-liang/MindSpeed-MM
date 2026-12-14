from types import MethodType, SimpleNamespace

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("megatron.core")

from megatron.core.dist_checkpointing.mapping import ShardedTensor, ShardedTensorFactory

from mindspeed_mm.models.text_decoder import qwen3vl_transformer_block as block_module
from mindspeed_mm.models.common.sharded_state_dict import remap_layer_axis


class _AdditiveLayer(torch.nn.Module):
    def __init__(self, layer_number):
        super().__init__()
        self.layer_number = layer_number

    def forward(self, hidden_states, context=None, **_kwargs):
        return hidden_states + self.layer_number, context


def test_decoder_layer_factory_remaps_built_glu_shards():
    tensor = torch.ones(8, 4)

    def build_fn(key, data, replica_id, flattened_range):
        del replica_id, flattened_range
        return {
            "gate": ShardedTensor.from_rank_offsets(
                key,
                data[:4],
                (0, 18, 36),
                prepend_axis_num=1,
            )
        }

    factory = ShardedTensorFactory(
        key="text_decoder.decoder.layers.mlp.linear_fc1.weight",
        data=tensor,
        build_fn=build_fn,
        merge_fn=lambda state: state,
    )

    remapped_factory = remap_layer_axis(
        factory,
        source_offset=18,
        target_offset=10,
        num_layers=28,
    )
    remapped_shard = remapped_factory.build()["gate"]

    assert remapped_shard.global_shape == (28, 4, 4)
    assert remapped_shard.global_offset == (10, 0, 0)


def test_checkpointed_forward_applies_deepstack_inside_recompute(monkeypatch):
    block = object.__new__(block_module.Qwen3vlTransformerBlock)
    torch.nn.Module.__init__(block)
    block.config = SimpleNamespace(
        fp8=False,
        distribute_saved_activations=False,
        recompute_method="uniform",
        recompute_num_layers=2,
    )
    block.num_layers_per_pipeline_rank = 2
    layers = [_AdditiveLayer(1), _AdditiveLayer(2)]
    block._get_layer = MethodType(lambda _self, index: layers[index], block)

    monkeypatch.setattr(
        block_module.tensor_parallel,
        "checkpoint",
        lambda forward_func, _distribute, *inputs: forward_func(*inputs),
    )

    hidden_states = torch.zeros(2, 1, 4, requires_grad=True)
    deepstack_embeds = [
        torch.full_like(hidden_states, 10.0, requires_grad=True),
        torch.full_like(hidden_states, 20.0, requires_grad=True),
    ]

    output = block._checkpointed_forward(
        hidden_states=hidden_states,
        attention_mask=None,
        context=None,
        context_mask=None,
        rotary_pos_emb=None,
        attention_bias=None,
        packed_seq_params=None,
        deepstack_visual_embeds=deepstack_embeds,
        use_inner_fp8_context=False,
    )

    torch.testing.assert_close(output, torch.full_like(output, 33.0))
    output.sum().backward()
    assert all(visual_embed.grad is not None for visual_embed in deepstack_embeds)
