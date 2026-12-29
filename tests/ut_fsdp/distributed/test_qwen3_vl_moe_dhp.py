"""CPU regression for Qwen3-VL-MoE DHP video routing, DeepStack, and aux_loss."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from transformers.models.qwen3_vl_moe.configuration_qwen3_vl_moe import Qwen3VLMoeConfig

from mindspeed_mm.fsdp.distributed.context_parallel.dhp_runtime import DHPContext, zigzag_indices
from mindspeed_mm.fsdp.models.qwen3vl_moe import modeling_qwen3_vl_moe as qwen_moe


class PositionGateLayer(nn.Module):
    def __init__(self, hidden_size: int, num_experts: int):
        super().__init__()
        self.mlp = SimpleNamespace(gate=nn.Linear(hidden_size, num_experts, bias=False))
        # Register gate parameters so autograd tracks gradients on the router.
        self.gate = self.mlp.gate

    def forward(self, hidden_states, position_embeddings, **kwargs):
        cos, sin = position_embeddings
        heads = hidden_states.size(-1) // cos.size(-1)
        out = hidden_states * cos.repeat(1, 1, heads) + sin.repeat(1, 1, heads)
        logits = self.gate(out.reshape(-1, out.size(-1)))
        probs = logits.softmax(dim=-1)
        return out + probs.sum(dim=-1, keepdim=True).view(out.size(0), out.size(1), 1) * 0.0


def tiny_moe_config():
    return Qwen3VLMoeConfig(
        vision_start_token_id=120,
        vision_end_token_id=121,
        image_token_id=122,
        video_token_id=123,
        text_config=dict(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=96,
            moe_intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            num_experts=4,
            num_experts_per_tok=2,
            decoder_sparse_step=1,
            router_aux_loss_coef=0.01,
            rope_scaling=dict(rope_type="default", mrope_section=[2, 3, 3]),
        ),
        vision_config=dict(
            depth=2,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            in_channels=3,
            patch_size=4,
            temporal_patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=64,
            num_position_embeddings=16,
            deepstack_visual_indexes=[0, 1],
        ),
        attn_implementation="eager",
    )


class TestQwen3VLMoeDHP(unittest.TestCase):
    def test_video_logits_deepstack_and_aux_loss_across_cp(self):
        torch.manual_seed(2026)
        config = tiny_moe_config()
        model = qwen_moe.Qwen3VLMoeForConditionalGeneration(config).train()
        language = model.model.language_model
        language.layers = nn.ModuleList(PositionGateLayer(64, 4) for _ in range(2))
        tokens = torch.arange(36).view(1, -1)
        for start in (7, 16):
            tokens[:, start:start + 6] = torch.tensor([120, 123, 123, 123, 123, 121])
        mask = torch.ones_like(tokens)
        mask[:, -4:] = 0
        data = dict(
            input_ids=tokens,
            attention_mask=mask,
            use_cache=False,
            pixel_values_videos=torch.randn(32, 3 * 2 * 4 * 4),
            video_grid_thw=torch.tensor([[2, 4, 4]]),
        )
        probe = torch.randn(1, 36, 128)
        ps = SimpleNamespace(is_cp_enable=lambda: False, is_ulysses_enable=lambda: False)
        with patch.object(qwen_moe, "get_parallel_state", return_value=ps):
            target = model(**data).logits
            (target * probe).sum().backward()
            vision = dict(model.model.visual.named_parameters())
            expected = {name: p.grad.clone() for name, p in vision.items()}

            language.config._attn_implementation = "flash_attention_2"
            with patch.object(
                model.model,
                "_get_dhp_video_features",
                side_effect=lambda pixels, grid, ctx, **kw: model.model.get_video_features(pixels, grid),
            ):
                for size in (1, 3):
                    combined = {name: torch.zeros_like(value) for name, value in expected.items()}
                    for rank in range(size):
                        ctx = DHPContext(None, tuple(range(size)), rank)
                        pos = zigzag_indices(tokens.size(1), ctx, tokens.device)
                        model.zero_grad(set_to_none=True)
                        output = model(**data, dhp_context=ctx, output_router_logits=True)
                        torch.testing.assert_close(output.logits, target.index_select(1, pos))
                        self.assertIsNone(output.loss)
                        (output.logits * probe.index_select(1, pos)).sum().backward()
                        for name, param in vision.items():
                            self.assertIsNotNone(param.grad, name)
                            combined[name] += param.grad
                    for name, value in expected.items():
                        torch.testing.assert_close(combined[name], value, rtol=3e-4, atol=3e-5)

    def test_trainer_accepts_qwen3_vl_moe_and_text_only(self):
        from dhp_accumulation_smoke import training_args
        from mindspeed_mm.fsdp.train.trainer import Trainer

        # Qwen3-VL-MoE with router_aux_loss_coef > 0 and recompute_scope="all"
        args = training_args(2, 2, 1)
        args.model.model_id = "qwen3_vl_moe"
        args.features.loss_cfg.router_aux_loss_coef = 0.01
        args.features.dhp.recompute_scope = "all"
        with patch.object(Trainer, "initialize", side_effect=StopIteration):
            with self.assertRaises(StopIteration):
                Trainer(args, dataloader_provider=lambda _: [])
        self.assertEqual(
            args.features.recompute_plan.apply_modules,
            ["model.visual.blocks.{*}", "model.language_model.layers.{*}"],
        )

        # Dense qwen3_vl still rejects router_aux_loss_coef > 0.
        dense_args = training_args(2, 2, 1)
        dense_args.model.model_id = "qwen3_vl"
        dense_args.features.loss_cfg.router_aux_loss_coef = 0.01
        with patch.object(Trainer, "initialize", side_effect=StopIteration):
            with self.assertRaisesRegex(ValueError, "unsupported aux loss"):
                Trainer(dense_args, dataloader_provider=lambda _: [])

        # Generic text-only LLM with recompute_scope="llm"
        text_args = training_args(2, 2, 1)
        text_args.model.model_id = "text_only"
        text_args.features.dhp.recompute_scope = "llm"
        with patch.object(Trainer, "initialize", side_effect=StopIteration):
            with self.assertRaises(StopIteration):
                Trainer(text_args, dataloader_provider=lambda _: [])
        self.assertEqual(text_args.features.recompute_plan.apply_modules, ["model.layers.{*}"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
