# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the Mistral3 FSDP2 model adapter."""

import inspect
import types

import pytest
import torch


def _tiny_mistral3_config():
    from transformers import Mistral3Config

    config = Mistral3Config(
        vision_config=dict(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            image_size=8,
            patch_size=2,
        ),
        text_config=dict(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            vocab_size=32,
        ),
        image_token_index=31,
        spatial_merge_size=2,
    )
    config._attn_implementation = "eager"
    return config


@pytest.mark.parametrize("context_parallel", [False, True])
@pytest.mark.parametrize("mask,error", [
    (torch.tensor([[1, 1, 2, 2]]), "neat_packing"),
    (torch.tensor([[0, 2, 1, 1]]), "neat_packing"),
    (torch.tensor([[0, 1, 1, 1]]), "right padding only"),
    (torch.tensor([[1, 0, 1, 1]]), "right padding only"),
    (torch.ones(1, 1, 4, 4), "2D right-padding"),
])
def test_unsupported_masks_fail_before_model_execution(monkeypatch, context_parallel, mask, error):
    from mindspeed_mm.fsdp.models.mistral3 import modeling_mistral3 as adapter

    model = adapter.Mistral3ForConditionalGenerationFSDP(_tiny_mistral3_config())
    model.config.text_config._attn_implementation = "flash_attention_2"
    monkeypatch.setattr(adapter, "_context_parallel_enabled", lambda: context_parallel)

    def unexpected_forward(*args, **kwargs):
        pytest.fail("Unsupported masks must be rejected before model execution or communication")

    monkeypatch.setattr(model.model, "forward", unexpected_forward)
    monkeypatch.setattr(model, "_context_parallel_model_forward", unexpected_forward)
    with pytest.raises(ValueError, match=error):
        model(input_ids=torch.ones(1, 4, dtype=torch.long), attention_mask=mask)


class TestPixtralVisionAttention:
    """Exercise model-side NPU Pixtral vision attention without touching shared flash_attn."""

    @staticmethod
    def _mock_npu_attention(monkeypatch):
        from mindspeed_mm.fsdp.models.mistral3 import modeling_mistral3 as adapter

        calls = []

        def attention(q, k, v, scale):
            weights = torch.matmul(q, k.transpose(-1, -2)) * scale
            weights = torch.softmax(weights, dim=-1, dtype=torch.float32).to(q.dtype)
            return torch.matmul(weights, v)

        def fusion_attention(q, k, v, heads, layout, **kwargs):
            calls.append((layout, kwargs.get("actual_seq_qlen"), kwargs.get("actual_seq_kvlen")))
            assert kwargs["atten_mask"] is None
            assert kwargs["sparse_mode"] == 0
            if layout == "BNSD":
                out = attention(q, k, v, kwargs["scale"])
            else:
                assert layout == "TND"
                ends = kwargs["actual_seq_qlen"]
                assert ends == kwargs["actual_seq_kvlen"]
                assert ends[-1] == q.shape[0] and ends[0] > 0
                parts = []
                start = 0
                for end in ends:
                    assert end > start
                    block = [x[start:end].transpose(0, 1).unsqueeze(0) for x in (q, k, v)]
                    parts.append(attention(*block, kwargs["scale"]).squeeze(0).transpose(0, 1))
                    start = end
                out = torch.cat(parts)
            return out, None

        monkeypatch.setattr(adapter, "IS_NPU_AVAILABLE", True)
        monkeypatch.setattr(
            adapter,
            "torch_npu",
            types.SimpleNamespace(npu_fusion_attention=fusion_attention),
            raising=False,
        )
        return adapter, calls

    @pytest.mark.parametrize("sizes", [[[4, 4], [4, 4]], [[4, 4], [4, 6]], [[4, 4]]])
    def test_images_match_individual_forward_and_gradients(self, monkeypatch, sizes):
        adapter, calls = self._mock_npu_attention(monkeypatch)
        torch.manual_seed(42)
        vision = adapter.Mistral3ForConditionalGenerationFSDP(_tiny_mistral3_config()).model.vision_tower.to(
            torch.bfloat16
        ).eval()

        images = torch.randn(len(sizes), 3, 4, 6, dtype=torch.bfloat16, requires_grad=True)
        expected = torch.cat([
            vision(images[i:i + 1], image_sizes=torch.tensor([size])).last_hidden_state
            for i, size in enumerate(sizes)
        ], dim=1)
        params = tuple(vision.parameters())
        expected_grads = torch.autograd.grad(expected.float().square().sum(), (images, *params))

        vision.config._attn_implementation = "flash_attention_2"
        actual = vision(images, image_sizes=torch.tensor(sizes)).last_hidden_state
        actual_grads = torch.autograd.grad(actual.float().square().sum(), (images, *params))

        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad, atol=5e-2, rtol=5e-2)
        expected_layout = "TND" if len(sizes) > 1 else "BNSD"
        assert calls[-1][0] == expected_layout

    def test_implicit_image_sizes_keep_images_separate(self, monkeypatch):
        adapter, calls = self._mock_npu_attention(monkeypatch)
        torch.manual_seed(42)
        vision = adapter.Mistral3ForConditionalGenerationFSDP(_tiny_mistral3_config()).model.vision_tower.to(
            torch.bfloat16
        ).eval()
        vision.config._attn_implementation = "flash_attention_2"
        out = vision(torch.randn(2, 3, 4, 6, dtype=torch.bfloat16))
        assert out.last_hidden_state.shape == (1, 12, 16)
        assert calls[-1] == ("TND", [6, 12], [6, 12])

    def test_vision_tower_never_invokes_shared_flash_attention(self, monkeypatch):
        """Model-side vision attention bypasses ALL_ATTENTION_FUNCTIONS/CP entirely."""
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        adapter, calls = self._mock_npu_attention(monkeypatch)

        def reject_shared_flash(*args, **kwargs):
            pytest.fail("Replicated Pixtral vision tower must not enter shared flash_attn / CP dispatch")

        monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "flash_attention_2", reject_shared_flash)
        vision = adapter.Mistral3ForConditionalGenerationFSDP(_tiny_mistral3_config()).model.vision_tower.to(
            torch.bfloat16
        ).eval()
        vision.config._attn_implementation = "flash_attention_2"
        out = vision(torch.randn(2, 3, 4, 4, dtype=torch.bfloat16), image_sizes=torch.tensor([[4, 4], [4, 4]]))
        assert out.last_hidden_state.shape == (1, 8, 16)
        assert calls[-1] == ("TND", [4, 8], [4, 8])

    def test_fp32_falls_back_without_calling_npu_fusion_attention(self, monkeypatch):
        """``npu_fusion_attention`` rejects FP32; FP32 inputs must delegate cleanly to upstream."""
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        adapter, calls = self._mock_npu_attention(monkeypatch)
        fallback_calls = []

        def stub_flash(module, q, k, v, attention_mask, **kwargs):
            fallback_calls.append(q.dtype)
            return q.transpose(1, 2), None

        monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "flash_attention_2", stub_flash)
        vision = adapter.Mistral3ForConditionalGenerationFSDP(_tiny_mistral3_config()).model.vision_tower.float().eval()
        vision.config._attn_implementation = "flash_attention_2"
        out = vision(torch.randn(1, 3, 4, 4, dtype=torch.float32), image_sizes=torch.tensor([[4, 4]]))
        assert out.last_hidden_state.shape == (1, 4, 16)
        assert calls == []
        assert fallback_calls == [torch.float32]


def test_kv_cache_disabled_across_init_and_overwrite_config():
    from mindspeed_mm.fsdp.models.mistral3.modeling_mistral3 import Mistral3ForConditionalGenerationFSDP

    cfg1 = _tiny_mistral3_config()
    cfg1.use_cache = True
    cfg1.text_config.use_cache = True
    Mistral3ForConditionalGenerationFSDP.overwrite_transformer_config(cfg1, model_args=object())
    assert cfg1.use_cache is False
    assert cfg1.text_config.use_cache is False

    cfg2 = _tiny_mistral3_config()
    cfg2.use_cache = True
    cfg2.text_config.use_cache = True
    model = Mistral3ForConditionalGenerationFSDP(cfg2)
    assert model.config.use_cache is False
    assert model.config.text_config.use_cache is False


class TestChunkLossBranch:
    """``forward`` must hand the loss function to ``lm_head`` when chunk loss is enabled."""

    HIDDEN = torch.arange(24, dtype=torch.float32).reshape(1, 4, 6)

    @classmethod
    def _stub(cls, enable_chunk_loss, return_dict=True, enable_dynamic_chunk_loss=False):
        outputs_hidden = cls.HIDDEN
        calls = {}

        class _Outputs:
            past_key_values = "pkv"
            hidden_states = "hs"
            attentions = "attn"
            image_hidden_states = "ihs"

            def __getitem__(self, index):
                return outputs_hidden

        def model(**kw):
            calls["model_kwargs"] = kw
            return _Outputs()

        def lm_head(h, *args):
            calls["lm_head_hidden"] = h
            calls["lm_head_args"] = args
            return torch.tensor(1.5) if args else torch.zeros(1, h.shape[1], 3)

        def loss_function(**kwargs):
            calls["loss_function_kwargs"] = kwargs
            return torch.tensor(2.5)

        stub = types.SimpleNamespace(
            model=model,
            lm_head=lm_head,
            loss_function=loss_function,
            enable_chunk_loss=enable_chunk_loss,
            enable_dynamic_chunk_loss=enable_dynamic_chunk_loss,
            config=types.SimpleNamespace(
                output_attentions=False,
                output_hidden_states=False,
                return_dict=return_dict,
                text_config=types.SimpleNamespace(vocab_size=3),
            ),
        )
        return stub, calls

    @staticmethod
    def _chunk_forward(stub, **kwargs):
        from mindspeed_mm.fsdp.models.mistral3.modeling_mistral3 import (
            Mistral3ForConditionalGenerationFSDP,
        )

        return Mistral3ForConditionalGenerationFSDP._feature_forward(stub, **kwargs)

    def test_loss_function_and_labels_reach_lm_head(self):
        labels = torch.zeros(1, 4, dtype=torch.long)
        stub, calls = self._stub(True)
        out = self._chunk_forward(stub, labels=labels)
        assert calls["lm_head_args"][0] is stub.loss_function
        assert calls["lm_head_args"][1] is labels
        assert out.loss == torch.tensor(1.5)
        assert out.logits is None
        assert "loss_function_kwargs" not in calls

    def test_dynamic_chunk_loss_reaches_lm_head(self):
        labels = torch.zeros(1, 4, dtype=torch.long)
        stub, calls = self._stub(False, enable_dynamic_chunk_loss=True)
        out = self._chunk_forward(stub, labels=labels)
        assert calls["lm_head_args"][0] is stub.loss_function
        assert calls["lm_head_args"][1] is labels
        assert out.logits is None

    def test_logits_to_keep_slices_the_hidden_states(self):
        stub, calls = self._stub(True)
        self._chunk_forward(stub, labels=torch.zeros(1, 2, dtype=torch.long), logits_to_keep=2)
        assert torch.equal(calls["lm_head_hidden"], self.HIDDEN[:, -2:, :])

    def test_passthrough_fields_come_from_the_inner_model(self):
        stub, _ = self._stub(True)
        out = self._chunk_forward(stub, labels=torch.zeros(1, 4, dtype=torch.long))
        assert (out.past_key_values, out.hidden_states, out.attentions, out.image_hidden_states) == (
            "pkv",
            "hs",
            "attn",
            "ihs",
        )

    def test_return_dict_false_yields_a_tuple(self):
        stub, _ = self._stub(True)
        out = self._chunk_forward(stub, labels=torch.zeros(1, 4, dtype=torch.long), return_dict=False)
        assert isinstance(out, tuple)

    def test_disabled_delegates_to_upstream(self, monkeypatch):
        from transformers import Mistral3Config, Mistral3ForConditionalGeneration

        from mindspeed_mm.fsdp.models.mistral3.modeling_mistral3 import (
            Mistral3ForConditionalGenerationFSDP,
        )

        seen = {}

        def upstream_forward(self, *args, **kwargs):
            seen["args"] = (args, kwargs)
            return "upstream-output"

        monkeypatch.setattr(Mistral3ForConditionalGeneration, "forward", upstream_forward)
        model = object.__new__(Mistral3ForConditionalGenerationFSDP)
        model.config = Mistral3Config()
        model.enable_chunk_loss = False
        assert model.forward(labels="L", logits_to_keep=3) == "upstream-output"
        args, kwargs = seen["args"]
        assert args == ()
        assert kwargs["labels"] == "L"
        assert kwargs["logits_to_keep"] == 3

    def test_signature_matches_upstream_forward(self):
        from transformers import Mistral3ForConditionalGeneration

        from mindspeed_mm.fsdp.models.mistral3.modeling_mistral3 import (
            Mistral3ForConditionalGenerationFSDP,
        )

        def names(func):
            return [
                p.name
                for p in inspect.signature(func).parameters.values()
                if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
            ]

        upstream_names = names(Mistral3ForConditionalGeneration.forward)
        assert names(Mistral3ForConditionalGenerationFSDP.forward) == upstream_names
        assert names(Mistral3ForConditionalGenerationFSDP._feature_forward) == upstream_names

    def test_missing_attribute_defaults_to_upstream(self, monkeypatch):
        from transformers import Mistral3Config, Mistral3ForConditionalGeneration

        from mindspeed_mm.fsdp.models.mistral3.modeling_mistral3 import (
            Mistral3ForConditionalGenerationFSDP,
        )

        monkeypatch.setattr(
            Mistral3ForConditionalGeneration, "forward", lambda self, **kw: "upstream-output"
        )
        model = object.__new__(Mistral3ForConditionalGenerationFSDP)
        model.config = Mistral3Config()
        assert not hasattr(model, "enable_chunk_loss")
        assert model.forward(labels="L") == "upstream-output"


class TestContextParallelBranch:
    """``forward`` must split the sequence itself when context parallelism is enabled."""

    @staticmethod
    def _module():
        from mindspeed_mm.fsdp.models.mistral3 import modeling_mistral3

        return modeling_mistral3

    def test_context_parallel_alone_takes_the_feature_path(self, monkeypatch):
        from transformers import Mistral3Config, Mistral3ForConditionalGeneration

        module = self._module()
        monkeypatch.setattr(
            Mistral3ForConditionalGeneration, "forward", lambda self, **kw: "upstream-output"
        )
        monkeypatch.setattr(module, "_context_parallel_enabled", lambda: True)
        monkeypatch.setattr(
            module.Mistral3ForConditionalGenerationFSDP,
            "_feature_forward",
            lambda self, **kw: "feature-output",
        )
        model = object.__new__(module.Mistral3ForConditionalGenerationFSDP)
        model.config = Mistral3Config()
        model.enable_chunk_loss = False
        assert model.forward(labels="L") == "feature-output"

    def _cp_stub(self, monkeypatch, calls):
        module = self._module()

        def split(tensor, dim):
            calls.setdefault("split_dims", []).append((tuple(tensor.shape), dim))
            half = tensor.shape[dim] // 2
            return tensor.narrow(dim, 0, half)

        monkeypatch.setattr(module, "split_forward_gather_backward_with_cp", split)

        def get_image_features(**kw):
            calls["image_kwargs"] = kw
            return [torch.ones(2, 6)]

        def language_model(**kw):
            calls["decoder_kwargs"] = kw
            return types.SimpleNamespace(image_hidden_states=None)

        model = types.SimpleNamespace(
            get_input_embeddings=lambda: (lambda ids: torch.zeros(1, 4, 6)),
            get_image_features=get_image_features,
            get_placeholder_mask=lambda ids, inputs_embeds, image_features: torch.zeros(
                1, 4, 6, dtype=torch.bool
            ),
            language_model=language_model,
        )
        stub = types.SimpleNamespace(
            model=model, config=types.SimpleNamespace(vision_feature_layer=-1)
        )
        return module, stub

    def test_positions_are_global_and_split_with_the_sequence(self, monkeypatch):
        calls = {}
        module, stub = self._cp_stub(monkeypatch, calls)
        module.Mistral3ForConditionalGenerationFSDP._context_parallel_model_forward(
            stub, input_ids=torch.zeros(1, 4, dtype=torch.long)
        )
        assert calls["split_dims"] == [((1, 4, 6), 1), ((1, 4), 1), ((1, 4), 1)]
        assert calls["decoder_kwargs"]["inputs_embeds"].shape == (1, 2, 6)
        assert torch.equal(calls["decoder_kwargs"]["cache_position"], torch.arange(2))
        assert calls["decoder_kwargs"]["attention_mask"] is None
        assert calls["decoder_kwargs"]["total_seq_len"] == 4

    def test_loss_is_summed_across_the_context_parallel_group(self, monkeypatch):
        module = self._module()
        monkeypatch.setattr(module, "_context_parallel_enabled", lambda: True)
        monkeypatch.setattr(
            module, "get_parallel_state", lambda: types.SimpleNamespace(get_cp_group=lambda: "cp")
        )
        seen = {}

        def gather(tensor, group, dim):
            seen["group"] = group
            return torch.cat([tensor, tensor], dim=dim)

        monkeypatch.setattr(module, "gather_forward_split_backward", gather)

        stub, _ = TestChunkLossBranch._stub(True)
        stub._context_parallel_model_forward = lambda **kw: (
            TestChunkLossBranch._stub(True)[0].model(**kw),
            "ihs",
        )
        out = module.Mistral3ForConditionalGenerationFSDP._feature_forward(
            stub, labels=torch.zeros(1, 4, dtype=torch.long)
        )
        assert seen["group"] == "cp"
        assert out.loss.item() == pytest.approx(3.0)
