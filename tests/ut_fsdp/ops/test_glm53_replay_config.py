"""Check runtime mHC replay routing without loading NPU dependencies."""

import ast
import logging
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


class ReplayConfigTest(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[3]
        path = root / "mindspeed_mm/fsdp/models/glm5_next/modeling_glm5_next.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        model = next(node for node in tree.body
                     if isinstance(node, ast.ClassDef) and node.name == "Glm5NextForConditionalGeneration")
        function = next(node for node in model.body
                        if isinstance(node, ast.FunctionDef) and node.name == "overwrite_transformer_config")
        function.decorator_list = []
        self.load_replay = Mock()
        self.is_arch35 = Mock(return_value=True)
        namespace = dict(logger=logging.getLogger(__name__), load_mhc_replay_op=self.load_replay,
                         is_arch35=self.is_arch35)
        namespace.update(IMPL_EAGER="eager", IMPL_TRITON="triton", IMPL_ASCENDC="ascendc",
                         IMPL_DENSE="dense", IMPL_FOR_KDA=("eager", "triton", "ascendc"),
                         IMPL_FOR_CAUSAL_CONV=("eager", "triton", "ascendc"),
                         IMPL_FOR_DSA=("dense", "sfa"), IMPL_FOR_INDEXER=("eager", "triton"))
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
        self.overwrite = namespace[function.name]
        self.config = SimpleNamespace(text_config=SimpleNamespace())
        self.scope = SimpleNamespace(cache_ops=["cann_ops_transformer.mhc_pre_sinkhorn.default"])

    def apply(self, recompute=True, reentrant=False, scopes=None):
        plan = SimpleNamespace(use_reentrant=reentrant, op_replay_scopes=scopes or [])
        features = SimpleNamespace(recompute=recompute, recompute_plan=plan)
        return self.overwrite(self.config, SimpleNamespace(), features)

    def test_matching_scope_loads_dispatcher_before_feature_wiring(self):
        result = self.apply(scopes=[self.scope])
        self.assertIs(result, self.config)
        self.assertTrue(result.text_config._mhc_pre_op_replay)
        self.load_replay.assert_called_once_with()

    def test_reentrant_and_disabled_checkpoint_do_not_enable_replay(self):
        for recompute, reentrant in [(False, False), (True, True)]:
            with self.subTest(recompute=recompute, reentrant=reentrant):
                result = self.apply(recompute, reentrant, [self.scope])
                self.assertFalse(result.text_config._mhc_pre_op_replay)
        self.load_replay.assert_not_called()

    def test_unrelated_scope_preserves_unfused_model_path(self):
        scope = SimpleNamespace(cache_ops=["aten.matmul.default"])
        self.assertFalse(self.apply(scopes=[scope]).text_config._mhc_pre_op_replay)
        self.load_replay.assert_not_called()

    def test_reusing_config_clears_previous_runtime_replay_state(self):
        self.apply(scopes=[self.scope])
        self.assertFalse(self.apply().text_config._mhc_pre_op_replay)
        self.assertEqual(self.load_replay.call_count, 1)

    def test_vision_rope_is_opt_in_and_config_can_be_reused(self):
        self.config.vision_config = SimpleNamespace()
        self.apply()
        self.assertFalse(self.config.vision_config.use_fused_vision_rope)
        self.overwrite(self.config, SimpleNamespace(use_fused_vision_rope=True), SimpleNamespace())
        self.assertTrue(self.config.vision_config.use_fused_vision_rope)
        self.apply()
        self.assertFalse(self.config.vision_config.use_fused_vision_rope)

    def test_optimization_options_reject_non_boolean_settings(self):
        for name in ("use_fused_vision_rope", "retain_vision_inputs_until_backward",
                     "moe_reuse_received_rows", "kda_fp32_rmsnorm_gated"):
            for value in ("false", 1, None):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, "must be a boolean"):
                        self.overwrite(self.config, SimpleNamespace(**{name: value}), SimpleNamespace())

    def test_device_independent_options_can_be_enabled_and_reset_on_a3_and_a5(self):
        self.config.vision_config = SimpleNamespace()
        names = ("use_fused_vision_rope", "retain_vision_inputs_until_backward", "moe_reuse_received_rows")
        for arch35 in (False, True):
            self.is_arch35.return_value = arch35
            for name in names:
                with self.subTest(arch35=arch35, name=name):
                    self.apply()
                    self.overwrite(self.config, SimpleNamespace(**{name: True}), SimpleNamespace())
                    for config in (self.config, self.config.text_config, self.config.vision_config):
                        self.assertTrue(getattr(config, name))
                        self.assertFalse(config.kda_fp32_rmsnorm_gated)
                    self.apply()
                    for config in (self.config, self.config.text_config, self.config.vision_config):
                        self.assertFalse(getattr(config, name))

    def test_fp32_rmsnorm_retains_its_own_architecture_requirement(self):
        args = SimpleNamespace(kda_fp32_rmsnorm_gated=True)
        self.is_arch35.return_value = False
        self.assertFalse(self.apply().text_config.kda_fp32_rmsnorm_gated)
        with self.assertRaisesRegex(ValueError, "kda_fp32_rmsnorm_gated.*only on Ascend 950PR"):
            self.overwrite(self.config, args, SimpleNamespace())
        self.is_arch35.return_value = True
        self.overwrite(self.config, args, SimpleNamespace())
        self.assertTrue(self.config.text_config.kda_fp32_rmsnorm_gated)

    def test_a5_can_still_enable_all_four_options_together(self):
        names = ("use_fused_vision_rope", "retain_vision_inputs_until_backward",
                 "moe_reuse_received_rows", "kda_fp32_rmsnorm_gated")
        self.config.vision_config = SimpleNamespace()
        self.overwrite(self.config, SimpleNamespace(**dict.fromkeys(names, True)), SimpleNamespace())
        for config in (self.config, self.config.text_config, self.config.vision_config):
            for name in names:
                self.assertTrue(getattr(config, name))


if __name__ == "__main__":
    unittest.main()
