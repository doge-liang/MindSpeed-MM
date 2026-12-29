"""Unit tests for model-agnostic DHP adapter registry, cost scope, and helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from runpy import run_path
import sys
from types import SimpleNamespace
import unittest

try:
    import torch
    from torch import nn
except ModuleNotFoundError:
    torch = None
    nn = None

from dhp_cost_fixture import cost_profile

_cp_dir = Path(__file__).resolve().parents[3] / "mindspeed_mm/fsdp/distributed/context_parallel"
DHPTimeEstimator = run_path(str(_cp_dir / "dhp_cost.py"))["DHPTimeEstimator"]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


dhp_adapter = _load_module("dhp_adapter_direct", _cp_dir / "dhp_adapter.py")


class TestDHPAdapterRegistry(unittest.TestCase):
    def test_builtin_adapters_registered_and_resolved(self):
        registered = dhp_adapter.registered_dhp_adapters()
        for name in ("glm4v_moe", "llava", "qwen3_vl", "qwen3_vl_moe", "text_moe", "text_only"):
            self.assertIn(name, registered)

        llava = dhp_adapter.resolve_dhp_adapter("llava")
        self.assertEqual(llava.name, "llava")
        self.assertTrue(llava.supports_multimodal)
        self.assertFalse(llava.supports_moe_aux_loss)
        self.assertEqual(llava.recompute_module_patterns("vision"), ["model.vision_tower.vision_model.encoder.layers.{*}"])

        glm4v = dhp_adapter.resolve_dhp_adapter("glm4v_moe")
        self.assertEqual(glm4v.name, "glm4v_moe")
        self.assertTrue(glm4v.supports_multimodal)
        self.assertTrue(glm4v.supports_moe_aux_loss)
        self.assertEqual(glm4v.recompute_module_patterns("vision"), ["model.visual.blocks.{*}"])

        qwen_dense = dhp_adapter.resolve_dhp_adapter("qwen3_vl")
        self.assertEqual(qwen_dense.name, "qwen3_vl")
        self.assertTrue(qwen_dense.supports_multimodal)
        self.assertFalse(qwen_dense.supports_moe_aux_loss)

        qwen_moe = dhp_adapter.resolve_dhp_adapter("qwen3_vl_moe")
        self.assertEqual(qwen_moe.name, "qwen3_vl_moe")
        self.assertTrue(qwen_moe.supports_multimodal)
        self.assertTrue(qwen_moe.supports_moe_aux_loss)

        text = dhp_adapter.resolve_dhp_adapter("text_only")
        self.assertEqual(text.name, "text_only")
        self.assertFalse(text.supports_multimodal)
        self.assertFalse(text.supports_moe_aux_loss)

        # Standard HF text CausalLM without explicit registration falls back to text_only / text_moe.
        hf_dense_cfg = SimpleNamespace(model_type="llama", hidden_size=128)
        self.assertEqual(dhp_adapter.resolve_dhp_adapter("llama3", hf_dense_cfg).name, "text_only")
        hf_moe_cfg = SimpleNamespace(model_type="qwen3_moe", num_experts=8)
        self.assertEqual(dhp_adapter.resolve_dhp_adapter("qwen3_moe", hf_moe_cfg).name, "text_moe")

        # Backward compatibility: router constructed with Qwen3-VL config and no model_id.
        qwen_cfg = SimpleNamespace(vision_config=SimpleNamespace(), video_token_id=123)
        self.assertEqual(dhp_adapter.resolve_dhp_adapter(None, qwen_cfg).name, "qwen3_vl")
        qwen_moe_cfg = SimpleNamespace(model_type="qwen3_vl_moe", vision_config=SimpleNamespace(), video_token_id=123)
        self.assertEqual(dhp_adapter.resolve_dhp_adapter(None, qwen_moe_cfg).name, "qwen3_vl_moe")

    def test_unsupported_and_unregistered_multimodal_rejected(self):
        for bad_id in ("qwen3_5", "qwen3_5_moe", "wan2_2_predictor"):
            with self.assertRaisesRegex(ValueError, "does not support"):
                dhp_adapter.resolve_dhp_adapter(bad_id)

        unregistered_vlm_cfg = SimpleNamespace(model_type="custom_vlm", vision_config=SimpleNamespace())
        with self.assertRaisesRegex(ValueError, "No DHPModelAdapter registered"):
            dhp_adapter.resolve_dhp_adapter("custom_vlm", unregistered_vlm_cfg)

    def test_custom_adapter_registration(self):
        class CustomVLMAdapter(dhp_adapter.DHPModelAdapter):
            name = "custom_vlm_test"
            supports_multimodal = True

            def recompute_module_patterns(self, scope: str) -> list[str]:
                return ["vision.layers.{*}"] if scope == "vision" else ["llm.layers.{*}"]

        adapter = CustomVLMAdapter()
        try:
            dhp_adapter.register_dhp_adapter("custom_vlm_test", adapter)
            resolved = dhp_adapter.resolve_dhp_adapter("custom_vlm_test")
            self.assertIs(resolved, adapter)
            self.assertEqual(resolved.recompute_module_patterns("vision"), ["vision.layers.{*}"])
        finally:
            dhp_adapter._DHP_ADAPTERS.pop("custom_vlm_test", None)

    def test_recompute_module_patterns_per_adapter(self):
        qwen = dhp_adapter.resolve_dhp_adapter("qwen3_vl_moe")
        self.assertEqual(qwen.recompute_module_patterns("none"), [])
        self.assertEqual(qwen.recompute_module_patterns("vision"), ["model.visual.blocks.{*}"])
        self.assertEqual(qwen.recompute_module_patterns("llm"), ["model.language_model.layers.{*}"])
        self.assertEqual(
            qwen.recompute_module_patterns("all"),
            ["model.visual.blocks.{*}", "model.language_model.layers.{*}"],
        )

        text = dhp_adapter.resolve_dhp_adapter("text_only")
        self.assertEqual(text.recompute_module_patterns("llm"), ["model.layers.{*}"])
        self.assertEqual(text.recompute_module_patterns("all"), ["model.layers.{*}"])
        with self.assertRaisesRegex(ValueError, "no vision tower"):
            text.recompute_module_patterns("vision")

    def test_cost_scope_model_id_and_modalities(self):
        profile = dict(cost_profile())
        profile["scope"] = {"world_size": 8, "input_modality": "text", "model_id": "qwen3_vl_moe"}
        estimator = DHPTimeEstimator.from_profile(profile)
        estimator.check_scope(8, None, None, model_id="qwen3_vl_moe", input_modality="text")
        with self.assertRaisesRegex(ValueError, "model_id"):
            estimator.check_scope(8, None, None, model_id="qwen3_vl", input_modality="text")

        for modality in ("text", "video", "image", "multimodal"):
            mod_profile = dict(cost_profile())
            mod_profile["scope"] = {"input_modality": modality}
            est = DHPTimeEstimator.from_profile(mod_profile)
            est.check_scope(4, None if modality == "text" else 1, None if modality == "text" else True,
                            input_modality=modality)

        # Legacy profiles without model_id remain compatible with any model_id.
        legacy_profile = dict(cost_profile())
        legacy_profile["scope"] = {"world_size": 4, "input_modality": "video"}
        legacy = DHPTimeEstimator.from_profile(legacy_profile)
        legacy.check_scope(4, 1, False, model_id="qwen3_vl_moe")


@unittest.skipIf(torch is None, "PyTorch is required for tensor-level DHP helper tests")
class TestDHPGenericModelHelpers(unittest.TestCase):
    def test_text_adapter_packed_1d_position_ids(self):
        adapter = dhp_adapter.resolve_dhp_adapter("text_only")
        ids = torch.zeros((2, 10), dtype=torch.long)
        pos, visual_pos = adapter.build_packed_position_ids(
            ids,
            lengths=(5, 4),
            samples=(0, 1),
            padded=(6, 4),
            cp_size=1,
            vision_meta=None,
            model_config=SimpleNamespace(model_type="llama"),
            cache_rope_index=True,
        )
        self.assertIsNone(visual_pos)
        self.assertEqual(pos.tolist(), [[0, 1, 2, 3, 4, 0, 0, 1, 2, 3]])

        # Synthetic tests without model_config preserve (None, None).
        self.assertEqual(
            adapter.build_packed_position_ids(
                ids, (5, 4), (0, 1), (6, 4), 1, None, None, cache_rope_index=True
            ),
            (None, None),
        )

    def test_call_dhp_model_generic_causal_lm_zigzag_slicing(self):
        from mindspeed_mm.fsdp.distributed.context_parallel.dhp_model_utils import (
            call_dhp_model,
            model_accepts_dhp_context,
        )
        from mindspeed_mm.fsdp.distributed.context_parallel.dhp_runtime import DHPContext

        captured = {}

        class StandardHFCausalLM(nn.Module):
            def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False, **kwargs):
                captured["input_ids"] = input_ids.clone()
                captured["attention_mask"] = attention_mask
                captured["position_ids"] = position_ids.clone()
                captured["use_cache"] = use_cache
                captured["kwargs"] = dict(kwargs)
                return SimpleNamespace(logits=input_ids.float().unsqueeze(-1))

        model = StandardHFCausalLM()
        self.assertFalse(model_accepts_dhp_context(model))
        ctx = DHPContext(None, (0, 1), 1)
        tokens = torch.arange(12, dtype=torch.long).unsqueeze(0)
        pos = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 0, 0, 1, 2, 3]], dtype=torch.long)
        out = call_dhp_model(
            model,
            {
                "input_ids": tokens,
                "attention_mask": torch.ones_like(tokens, dtype=torch.bool),
                "position_ids": pos,
                "dhp_segment_lengths": (8, 4),
                "dhp_validated_attention_mask": True,
            },
            ctx,
        )
        # Segment 0 (len 8, CP2 -> chunks of 2): rank 1 owns [2, 3, 4, 5].
        # Segment 1 (len 4, CP2 -> chunks of 1): rank 1 owns [9, 10].
        self.assertEqual(captured["input_ids"].tolist(), [[2, 3, 4, 5, 9, 10]])
        self.assertEqual(captured["position_ids"].tolist(), [[2, 3, 4, 5, 1, 2]])
        self.assertIsNone(captured["attention_mask"])
        self.assertFalse(captured["use_cache"])
        self.assertIs(captured["kwargs"]["dhp_context"], ctx)
        self.assertTrue(captured["kwargs"]["dhp_auto_bnsd"])
        self.assertEqual(captured["kwargs"]["dhp_segment_lengths"], (8, 4))
        self.assertEqual(out.logits.shape, (1, 6, 1))

        # Real HF configs set _attn_implementation; non-flash implementations must fail fast.
        model.config = SimpleNamespace(_attn_implementation="sdpa")
        with self.assertRaisesRegex(ValueError, "flash_attention_2"):
            call_dhp_model(model, {"input_ids": tokens}, ctx)

    def test_sharded_vision_owners_normalizes_single_and_deepstack_outputs(self):
        from mindspeed_mm.fsdp.distributed.context_parallel.dhp_vision_shards import _normalize_vision_levels

        main = torch.randn(4, 8)
        deep = [torch.randn(4, 8), torch.randn(4, 8)]
        levels, has_deep = _normalize_vision_levels(((main,), deep))
        self.assertTrue(has_deep)
        self.assertEqual(len(levels), 3)

        levels_single, has_deep_single = _normalize_vision_levels(main)
        self.assertFalse(has_deep_single)
        self.assertEqual(len(levels_single), 1)
        self.assertTrue(torch.equal(levels_single[0], main))

        levels_tuple, has_deep_tuple = _normalize_vision_levels((main,))
        self.assertFalse(has_deep_tuple)
        self.assertEqual(len(levels_tuple), 1)


if __name__ == "__main__":
    unittest.main()
