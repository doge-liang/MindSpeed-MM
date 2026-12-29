"""CPU regression for video merging, mRoPE and DeepStack across zigzag partitions.

The real Qwen3-VL vision tower runs in eager mode. Pointwise language layers
isolate the multimodal token mapping without requiring a distributed attention
kernel. The distributed tests exercise attention and FSDP separately.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig

from mindspeed_mm.fsdp.distributed.context_parallel.dhp_runtime import DHPContext, zigzag_indices
from mindspeed_mm.fsdp.models.qwen3vl import modeling_qwen3_vl as qwen


class PositionLayer(nn.Module):
    def forward(self, hidden_states, position_embeddings, **kwargs):
        cos, sin = position_embeddings
        heads = hidden_states.size(-1) // cos.size(-1)
        return hidden_states * cos.repeat(1, 1, heads) + sin.repeat(1, 1, heads)


def tiny_config():
    return Qwen3VLConfig(
        vision_start_token_id=120, vision_end_token_id=121, image_token_id=122, video_token_id=123,
        text_config=dict(vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                         rope_scaling=dict(rope_type="default", mrope_section=[2, 3, 3])),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=4,
                           in_channels=3, patch_size=4, temporal_patch_size=2, spatial_merge_size=2,
                           out_hidden_size=64, num_position_embeddings=16, deepstack_visual_indexes=[0, 1]),
        attn_implementation="eager",
    )


class UnreadableGrid(torch.Tensor):
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        raise AssertionError(f"DHP vision read grid_thw via {func.__name__}")


class TestDHPVideoFeatures(unittest.TestCase):
    def test_cached_vit_grid_matches_native_forward_and_backward(self):
        torch.manual_seed(2026)
        config = tiny_config().vision_config
        config._attn_implementation = "eager"
        config.num_position_embeddings = 36  # Four grid steps use fractional interpolation weights.
        patch_dim = config.in_channels * config.temporal_patch_size * config.patch_size ** 2
        ps = SimpleNamespace(is_cp_enable=lambda: False)
        with patch.object(qwen, "get_parallel_state", return_value=ps), patch.object(qwen, "_DHP_VIT_GRID_CACHE", {}):
            for dtype in (torch.float32, torch.bfloat16):
                visual = qwen.Qwen3VLVisionModel(config).to(dtype=dtype).train()
                for grid_tuples in (((1, 4, 2),), ((2, 4, 4),), ((1, 4, 2), (2, 2, 4))):
                    with self.subTest(dtype=dtype, grid_tuples=grid_tuples):
                        grid = torch.tensor(grid_tuples)
                        pixels = torch.randn(sum(t * h * w for t, h, w in grid_tuples), patch_dim, dtype=dtype)
                        native_pixels = pixels.clone().requires_grad_()
                        expected, expected_deep = visual(native_pixels, grid_thw=grid)
                        expected_levels = (expected, *expected_deep)
                        probes = [torch.randn_like(level, dtype=torch.float32) for level in expected_levels]
                        visual.zero_grad(set_to_none=True)
                        sum((level.float() * probe).sum()
                            for level, probe in zip(expected_levels, probes, strict=True)).backward()
                        weights = (visual.pos_embed.weight, visual.patch_embed.proj.weight)
                        expected_grads = [weight.grad.clone() for weight in weights]
                        visual.zero_grad(set_to_none=True)

                        # Neither the cache miss nor the hit may index, copy, or
                        # convert the grid tensor (including item() and tolist()).
                        unreadable_grid = grid.as_subclass(UnreadableGrid)
                        with torch.inference_mode():
                            cold, cold_deep = visual(pixels, grid_thw=unreadable_grid, dhp_grid_thw=grid_tuples)
                        self.assertTrue(torch.equal(cold, expected), "cache miss output")
                        for cold_level, expected_level in zip(cold_deep, expected_deep, strict=True):
                            self.assertTrue(torch.equal(cold_level, expected_level), "cache miss DeepStack")

                        dhp_pixels = pixels.clone().requires_grad_()
                        actual, actual_deep = visual(dhp_pixels, grid_thw=unreadable_grid, dhp_grid_thw=grid_tuples)
                        actual_levels = (actual, *actual_deep)
                        for actual_level, expected_level in zip(actual_levels, expected_levels, strict=True):
                            self.assertTrue(torch.equal(actual_level, expected_level), "cache hit output")
                        sum((level.float() * probe).sum()
                            for level, probe in zip(actual_levels, probes, strict=True)).backward()
                        self.assertTrue(torch.equal(dhp_pixels.grad, native_pixels.grad), "pixel gradient")
                        for weight, expected_grad in zip(weights, expected_grads, strict=True):
                            self.assertTrue(torch.equal(weight.grad, expected_grad), "embedding weight gradient")

    def test_cached_rope_matches_native_per_sample_and_packed(self):
        from mindspeed_mm.fsdp.train.dhp_text import compute_qwen3vl_video_rope_index

        config = tiny_config()
        model = SimpleNamespace(config=config)
        segments, expected = [], []
        for grid, tokens, width in (
            (None, (9, 6, 7), 6),
            ((1, 4, 2), (120, 123, 123, 121, 15), 5),
            ((2, 2, 4), (15, 120, 123, 123, 121, 1, 4, 120, 123, 123, 121, 8), 16),
            ((2, 4, 4), (120, 123, 123, 123, 123, 121, 120, 123, 123, 123, 123, 121), 16),
        ):
            with self.subTest(grid=grid, length=len(tokens), width=width):
                ids = torch.tensor((*tokens, *([0] * (width - len(tokens)))))
                mask = torch.arange(width)[None, :] < len(tokens)
                native, _ = qwen.Qwen3VLModel.get_rope_index(
                    model, ids[None], video_grid_thw=None if grid is None else torch.tensor([grid]),
                    attention_mask=mask,
                )
                positions = compute_qwen3vl_video_rope_index(ids, len(tokens), grid, config, padded_length=width)
                self.assertTrue(torch.equal(positions, native[:, 0]))
                self.assertTrue(torch.all(positions[:, len(tokens):] == 1))
                if grid is not None:
                    starts = (ids == config.vision_start_token_id).nonzero().flatten().tolist()
                    cached = compute_qwen3vl_video_rope_index(
                        ids, len(tokens), grid, config, padded_length=width, video_starts=tuple(starts),
                    )
                    self.assertTrue(torch.equal(cached, positions))
                segments.append(positions)
                expected.append(native)
        self.assertTrue(torch.equal(torch.cat(segments, dim=-1)[:, None], torch.cat(expected, dim=-1)))

        # The first feature block may start immediately in the helper's scanned
        # token slice. There is no preceding text range to materialize.
        start_zero = compute_qwen3vl_video_rope_index(torch.tensor([123, 123, 9]), 3, (1, 2, 4), config)
        self.assertTrue(torch.equal(start_zero, torch.tensor([[0, 0, 2], [0, 0, 2], [0, 1, 2]])))

    def test_standard_checkpoint_configuration(self):
        from dhp_accumulation_smoke import training_args
        from mindspeed_mm.fsdp.params.feature_args import OpReplayScopeConfig, RecomputePlanConfig
        from mindspeed_mm.fsdp.train.trainer import Trainer

        args = training_args(2, 2, 1)
        args.features.recompute = True
        plan = RecomputePlanConfig(apply_modules=["model.visual.blocks.{*}", "model.language_model.layers.{*}"])
        args.features.recompute_plan = plan
        with patch.object(Trainer, "initialize", side_effect=StopIteration):
            with self.assertRaises(StopIteration):
                Trainer(args, dataloader_provider=lambda _: [])
            self.assertEqual(args.training.global_batch_size, 4)
            plan.use_reentrant = True
            with self.assertRaisesRegex(ValueError, "non-reentrant"):
                Trainer(args, dataloader_provider=lambda _: [])
            plan.use_reentrant = False
            plan.op_replay_scopes = [OpReplayScopeConfig(apply_modules=["model.visual.blocks.{*}.attn"])]
            with self.assertRaisesRegex(ValueError, "without op replay"):
                Trainer(args, dataloader_provider=lambda _: [])

    def test_video_logits_and_local_feature_gradients(self):
        torch.manual_seed(2026)
        config = tiny_config()
        model = qwen.Qwen3VLForConditionalGeneration(config).train()
        language = model.model.language_model
        language.layers = nn.ModuleList(PositionLayer() for _ in range(2))
        tokens = torch.arange(36).view(1, -1)
        # Two timestamp-separated frames, with distinct visual rows. CP3
        # rank 0 takes positions 0–5 and 30–35, both completely non-visual.
        for start in (7, 16):
            tokens[:, start:start+6] = torch.tensor([120, 123, 123, 123, 123, 121])
        mask = torch.ones_like(tokens)
        mask[:, -4:] = 0
        data = dict(input_ids=tokens, attention_mask=mask, use_cache=False,
                    pixel_values_videos=torch.randn(32, 3 * 2 * 4 * 4),
                    video_grid_thw=torch.tensor([[2, 4, 4]]))
        probe = torch.randn(1, 36, 128)
        ps = SimpleNamespace(is_cp_enable=lambda: False, is_ulysses_enable=lambda: False)
        with patch.object(qwen, "get_parallel_state", return_value=ps):
            # Dense reference uses the native placeholder/mRoPE/deepstack path.
            target = model(**data).logits
            (target * probe).sum().backward()
            vision = dict(model.model.visual.named_parameters())
            expected = {name: p.grad.clone() for name, p in vision.items()}
            for merger in ("patch_embed.proj.weight", "merger.linear_fc2.weight",
                           "deepstack_merger_list.0.linear_fc2.weight", "deepstack_merger_list.1.linear_fc2.weight"):
                self.assertGreater(float(expected[merger].abs().max()), 0.)

            # The local text layers do not invoke FA; enable the DHP training
            # path after constructing the CPU/eager model.
            language.config._attn_implementation = "flash_attention_2"
            # The simulated ranks have no ProcessGroups. Feed each one dense
            # source features to isolate local mask/DeepStack routing; the real
            # subgroup VJP and spatial Ring are covered in dhp_qwen_video_gloo.
            with patch.object(model.model, "_get_dhp_video_features",
                              side_effect=lambda pixels, grid, ctx, **kw: model.model.get_video_features(pixels, grid)):
                self._check_local_positions(model, data, target, tokens, probe, vision, expected)

    def _check_local_positions(self, model, data, target, tokens, probe, vision, expected):
        for size in (1, 3):
            combined = {name: torch.zeros_like(value) for name, value in expected.items()}
            for rank in range(size):
                ctx = DHPContext(None, tuple(range(size)), rank)
                pos = zigzag_indices(tokens.size(1), ctx, tokens.device)
                model.zero_grad(set_to_none=True)
                actual = model(**data, dhp_context=ctx).logits
                torch.testing.assert_close(actual, target.index_select(1, pos))
                (actual * probe.index_select(1, pos)).sum().backward()
                for name, param in vision.items():
                    self.assertIsNotNone(param.grad, name)
                    if size == 3 and rank == 0:
                        self.assertEqual(torch.count_nonzero(param.grad).item(), 0, name)
                    combined[name] += param.grad
            for name, value in expected.items():
                torch.testing.assert_close(combined[name], value, rtol=3e-4, atol=3e-5)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
