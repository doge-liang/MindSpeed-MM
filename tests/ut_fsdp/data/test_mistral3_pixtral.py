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

"""Unit tests for the Magistral-Small-2509 (Mistral3) data-side registrations.

Covers the data-side hooks this model needs on the plugin-style FSDP2 backend:
the ``mistral`` conversation template, the ``pixtral`` multimodal plugin and its image-token
expansion, packed 1D ``position_ids`` padding, and the ``fix_mistral_regex`` processor argument.
All checks are CPU-only and need neither weights nor a device.
"""

import types

import pytest
import torch
from transformers import DataCollatorForSeq2Seq

from mindspeed_mm.fsdp.data.data_utils.func_utils import convert
from mindspeed_mm.fsdp.data.data_utils.func_utils.collator import MultiModalDataCollatorForSeq2Seq
from mindspeed_mm.fsdp.data.data_utils.func_utils.convert import (
    load_tokenizer, PackedSupervisedDatasetProcessor, SupervisedDatasetProcessor,
)
from mindspeed_mm.fsdp.data.data_utils.func_utils.mm_plugin import BasePlugin, IMAGE_PLACEHOLDER, PixtralPlugin
from mindspeed_mm.fsdp.data.data_utils.func_utils.model_args import ProcessorArguments
from mindspeed_mm.fsdp.data.data_utils.func_utils.template import TEMPLATES


class _StubProcessor:
    """Minimal stand-in for a Pixtral processor.

    ``process_messages`` only reads the patch geometry and the two break/end tokens; the
    image sizes come from ``_get_mm_inputs``, which the test replaces.
    """

    patch_size = 16
    spatial_merge_size = 1
    image_break_token = "[IMG_BREAK]"
    image_end_token = "[IMG_END]"
    image_processor = object()


class TestMistralTemplateRegistration:
    def test_registered_under_mistral_key(self):
        assert "mistral" in TEMPLATES

    def test_user_and_system_formats_match_mistral_chat_format(self):
        template = TEMPLATES["mistral"]
        assert template.format_user.apply(content="hi") == ["[INST]hi[/INST]"]
        assert template.format_system.apply(content="sys") == ["[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT]"]

    def test_uses_pixtral_plugin_with_img_token(self):
        template = TEMPLATES["mistral"]
        assert isinstance(template.mm_plugin, PixtralPlugin)
        assert template.mm_plugin.image_token == "[IMG]"

    def test_default_system_matches_magistral_template(self):
        template = TEMPLATES["mistral"]
        assert template.default_system == (
            "First draft your thinking process (inner monologue) until you arrive at a response. "
            "Format your response using Markdown, and use LaTeX for any mathematical equations. "
            "Write both your thoughts and the response in the same language as the input.\n\n"
            "Your thinking process must follow the template below:[THINK]Your thoughts or/and draft, "
            "like working through an exercise on scratch paper. Be as casual and as long as you want "
            "until you are confident to generate the response. Use the same language as the input."
            "[/THINK]Here, provide a self-contained response."
        )


class TestPixtralPluginExpansion:
    """The placeholder must expand to a per-patch grid, one break token per row, end token last."""

    @staticmethod
    def _plugin_with_sizes(monkeypatch, sizes):
        plugin = PixtralPlugin(image_token="[IMG]", video_token=None, audio_token=None)
        monkeypatch.setattr(
            PixtralPlugin,
            "_get_mm_inputs",
            lambda *args, **kwargs: {"pixel_values": [None], "image_sizes": torch.tensor(sizes)},
        )
        return plugin

    def test_single_image_expands_to_patch_grid(self, monkeypatch):
        # 32x48 image at patch_size 16 -> 2 rows of 3 tokens.
        plugin = self._plugin_with_sizes(monkeypatch, [[32, 48]])
        messages = [{"role": "user", "content": f"{IMAGE_PLACEHOLDER}what is this?"}]
        out = plugin.process_messages(messages, images=["dummy.jpg"], videos=[], audios=[], processor=_StubProcessor())
        assert out[0]["content"] == "[IMG][IMG][IMG][IMG_BREAK][IMG][IMG][IMG][IMG_END]what is this?"

    def test_assistant_turn_without_placeholder_is_untouched(self, monkeypatch):
        plugin = self._plugin_with_sizes(monkeypatch, [[32, 48]])
        messages = [
            {"role": "user", "content": f"{IMAGE_PLACEHOLDER}q"},
            {"role": "assistant", "content": "no image here"},
        ]
        out = plugin.process_messages(messages, images=["dummy.jpg"], videos=[], audios=[], processor=_StubProcessor())
        assert out[1]["content"] == "no image here"

    def test_original_messages_are_not_mutated(self, monkeypatch):
        plugin = self._plugin_with_sizes(monkeypatch, [[32, 48]])
        messages = [{"role": "user", "content": f"{IMAGE_PLACEHOLDER}q"}]
        plugin.process_messages(messages, images=["dummy.jpg"], videos=[], audios=[], processor=_StubProcessor())
        assert messages[0]["content"] == f"{IMAGE_PLACEHOLDER}q"

    def test_requires_image_sizes_from_processor(self, monkeypatch):
        plugin = PixtralPlugin(image_token="[IMG]", video_token=None, audio_token=None)
        monkeypatch.setattr(
            PixtralPlugin,
            "_get_mm_inputs",
            lambda *args, **kwargs: {"pixel_values": torch.zeros(1)},
        )

        with pytest.raises(ValueError, match="did not return `image_sizes`"):
            plugin.process_messages(
                [{"role": "user", "content": IMAGE_PLACEHOLDER}],
                images=["dummy.jpg"],
                videos=[],
                audios=[],
                processor=_StubProcessor(),
            )

    def test_text_only_does_not_call_image_processor(self, monkeypatch):
        plugin = PixtralPlugin(image_token="[IMG]", video_token=None, audio_token=None)

        def unexpected_image_processing(*args, **kwargs):
            pytest.fail("A text-only sample must not invoke the image processor")

        monkeypatch.setattr(plugin, "_get_mm_inputs", unexpected_image_processing)
        messages = [{"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}]
        actual = plugin.process_messages(messages, [], [], [], _StubProcessor())
        assert actual == messages
        assert actual is not messages and actual[0] is not messages[0]

    def test_text_only_still_checks_image_placeholder_count(self):
        plugin = PixtralPlugin(image_token="[IMG]", video_token=None, audio_token=None)
        with pytest.raises(ValueError):
            plugin.process_messages(
                [{"role": "user", "content": IMAGE_PLACEHOLDER}], [], [], [], _StubProcessor()
            )

    def test_rejects_partially_truncated_image_tokens(self, monkeypatch):
        plugin = self._plugin_with_sizes(monkeypatch, [[32, 48]])
        tokenizer = types.SimpleNamespace(convert_tokens_to_ids=lambda token: 7)

        error = plugin.validate_input_ids(
            input_ids=[7] * 5,
            untruncated_input_ids=[7] * 6,
            images=["dummy.jpg"],
            videos=[],
            audios=[],
            tokenizer=tokenizer,
        )

        assert error == "Pixtral image tokens were truncated: expected 6 image tokens for 1 image(s), got 5."

    def test_accepts_complete_image_tokens(self, monkeypatch):
        plugin = self._plugin_with_sizes(monkeypatch, [[32, 48]])
        tokenizer = types.SimpleNamespace(convert_tokens_to_ids=lambda token: 7)

        error = plugin.validate_input_ids(
            input_ids=[1, 7, 7, 7, 7, 7, 7, 2],
            untruncated_input_ids=[1, 7, 7, 7, 7, 7, 7, 2],
            images=["dummy.jpg"],
            videos=[],
            audios=[],
            tokenizer=tokenizer,
        )

        assert error is None

    def test_validation_reuses_the_tokenized_reference(self, monkeypatch):
        calls = 0

        def get_mm_inputs(*args, **kwargs):
            nonlocal calls
            calls += 1
            return {"pixel_values": [None], "image_sizes": torch.tensor([[32, 48]])}

        plugin = PixtralPlugin(image_token="[IMG]", video_token=None, audio_token=None)
        monkeypatch.setattr(PixtralPlugin, "_get_mm_inputs", get_mm_inputs)
        tokenizer = types.SimpleNamespace(convert_tokens_to_ids=lambda token: 7)
        plugin.process_messages(
            [{"role": "user", "content": IMAGE_PLACEHOLDER}],
            images=["dummy.jpg"],
            videos=[],
            audios=[],
            processor=_StubProcessor(),
        )
        error = plugin.validate_input_ids(
            input_ids=[7] * 6,
            untruncated_input_ids=[7] * 6,
            images=["dummy.jpg"],
            videos=[],
            audios=[],
            tokenizer=tokenizer,
        )

        assert error is None
        assert calls == 1


class TestTruncatedPixtralExampleFiltering:
    def test_drops_example_before_it_reaches_the_data_collator(self, monkeypatch):
        plugin = types.SimpleNamespace()
        dataset_processor = SupervisedDatasetProcessor(
            template=types.SimpleNamespace(mm_plugin=plugin),
            tokenizer=object(),
            processor=object(),
            data_args=object(),
        )
        monkeypatch.setattr(
            dataset_processor,
            "_encode_data_example_with_validation",
            lambda **kwargs: ([1, 2, 3], [-100, -100, 3], "incomplete image token sequence"),
        )

        result = dataset_processor.preprocess_dataset({
            "_prompt": [[{"role": "user", "content": "<image>question"}]],
            "_response": [[{"role": "assistant", "content": "answer"}]],
            "_system": [""],
            "_images": [["dummy.jpg"]],
            "_videos": [[]],
            "_audios": [[]],
        })

        assert result == {
            "input_ids": [],
            "attention_mask": [],
            "labels": [],
            "images": [],
            "videos": [],
            "audios": [],
        }

    def test_encode_data_example_preserves_two_tuple_return_signature(self, monkeypatch):
        dataset_processor = SupervisedDatasetProcessor(
            template=types.SimpleNamespace(mm_plugin=types.SimpleNamespace()),
            tokenizer=object(),
            processor=object(),
            data_args=object(),
        )
        monkeypatch.setattr(
            dataset_processor,
            "_encode_data_example_with_validation",
            lambda **kwargs: ([1, 2, 3], [-100, -100, 3], None),
        )
        out = dataset_processor._encode_data_example(
            prompt=[], response=[], system="", images=[], videos=[], audios=[], tools=[]
        )
        assert out == ([1, 2, 3], [-100, -100, 3])


class TestPackedPreprocessing:
    """Run the real encoder and packer, including image-token truncation checks."""

    @staticmethod
    def _processor(monkeypatch, plugin=None):
        plugin = plugin or PixtralPlugin(image_token="[IMG]", video_token=None, audio_token=None)

        def image_inputs(images, *args, **kwargs):
            sizes = [[64, 64] if image == "large.jpg" else [32, 32] for image in images]
            return {"image_sizes": torch.tensor(sizes)}

        monkeypatch.setattr(plugin, "_get_mm_inputs", image_inputs)

        def encode_multiturn(tokenizer, messages, *args):
            image_count = messages[0]["content"].count("[IMG]")
            return [([1] + [7] * image_count + [2], [3, 4])]

        return PackedSupervisedDatasetProcessor(
            template=types.SimpleNamespace(mm_plugin=plugin, efficient_eos=False, encode_multiturn=encode_multiturn),
            tokenizer=types.SimpleNamespace(eos_token_id=2, convert_tokens_to_ids=lambda token: 7),
            processor=_StubProcessor(),
            data_args=convert.DataArguments(mask_history=False, train_on_prompt=False, cutoff_len=12, neat_packing=False),
        )

    @staticmethod
    def _examples(image_lists):
        return {
            "_prompt": [[{"role": "user", "content": (IMAGE_PLACEHOLDER if images else "") + "question"}]
                        for images in image_lists],
            "_response": [[{"role": "assistant", "content": "answer"}] for _ in image_lists],
            "_system": [""] * len(image_lists),
            "_images": image_lists,
            "_videos": [[] for _ in image_lists],
            "_audios": [[] for _ in image_lists],
        }

    def test_shared_packer_accepts_generic_text_encoder(self, monkeypatch):
        plugin = BasePlugin(image_token=None, video_token=None, audio_token=None)
        result = self._processor(monkeypatch, plugin).preprocess_dataset(self._examples([[], []]))
        assert result["input_ids"] == [[1, 2, 3, 4, 1, 2, 3, 4]]
        assert result["cu_seqlens"] == [[0, 4, 8]]
        assert result["labels"][0][0] == result["labels"][0][4] == -100

    def test_generic_text_skips_untruncated_token_iteration(self, monkeypatch):
        class SliceOnlyTokens(list):
            def __iter__(self):
                pytest.fail("A no-op validator must not traverse untruncated token IDs")

        plugin = BasePlugin(image_token=None, video_token=None, audio_token=None)
        processor = self._processor(monkeypatch, plugin)
        monkeypatch.setattr(processor.template, "encode_multiturn", lambda *args: [(SliceOnlyTokens(range(1000)), [3, 4])])
        result = processor.preprocess_dataset(self._examples([[]]))
        assert result["input_ids"] == [list(range(10)) + [3, 4]]
        assert result["cu_seqlens"] == [[0, 12]]

    @pytest.mark.parametrize("mask_history", [False, True])
    @pytest.mark.parametrize("efficient_eos", [False, True])
    def test_validation_keeps_original_prefix_and_complete_turns(self, monkeypatch, mask_history, efficient_eos):
        plugin = BasePlugin(image_token=None, video_token=None, audio_token=None)
        processor = self._processor(monkeypatch, plugin)
        processor.template.efficient_eos = efficient_eos
        processor.data_args.mask_history = mask_history
        processor.data_args.cutoff_len = 5
        monkeypatch.setattr(plugin, "process_token_ids", lambda *args: ([17], [-100]))
        monkeypatch.setattr(processor.template, "encode_multiturn", lambda *args: [([1, 2], [3]), ([4, 5], [6])])
        seen = {}

        def validate(**kwargs):
            seen["reference"] = list(kwargs["untruncated_input_ids"])

        monkeypatch.setattr(plugin, "validate_input_ids", validate)
        result = processor.preprocess_dataset(self._examples([[]]))
        assert seen["reference"] == [17, 1, 2, 3, 4, 5, 6] + ([2] if efficient_eos else [])
        assert len(result["input_ids"][0]) == 5

    def test_mixed_text_and_image_samples_are_kept(self, monkeypatch):
        result = self._processor(monkeypatch).preprocess_dataset(self._examples([[], ["small.jpg"]]))
        assert result["images"] == [["small.jpg"]]
        assert result["input_ids"] == [[1, 7, 7, 7, 7, 2, 3, 4, 1, 2, 3, 4]]
        assert result["cu_seqlens"] == [[0, 8, 12]]
        assert result["position_ids"] == [[0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3]]

    def test_truncated_image_is_filtered_before_packing(self, monkeypatch):
        result = self._processor(monkeypatch).preprocess_dataset(self._examples([["large.jpg"], ["small.jpg"]]))
        assert result["images"] == [["small.jpg"]]
        assert result["cu_seqlens"] == [[0, 8]]
        assert result["input_ids"] == [[1, 7, 7, 7, 7, 2, 3, 4]]

    def test_all_invalid_samples_preserve_empty_output_columns(self, monkeypatch):
        result = self._processor(monkeypatch).preprocess_dataset(self._examples([["large.jpg"]]))
        assert result == {key: [] for key in (
            "input_ids", "attention_mask", "position_ids", "labels", "images", "videos", "audios", "cu_seqlens"
        )}

    def test_dataset_map_builds_a_new_packing_cache(self, monkeypatch, tmp_path):
        from datasets import Dataset

        processor = self._processor(monkeypatch)
        examples = self._examples([["large.jpg"], [], ["small.jpg"]])
        cache = tmp_path / "new_packing.arrow"
        result = Dataset.from_dict(examples).map(
            processor.preprocess_dataset, batched=True, remove_columns=list(examples),
            load_from_cache_file=False, cache_file_name=str(cache),
        )
        assert cache.is_file()
        assert len(result) == 1
        assert result[0]["cu_seqlens"] == [0, 8, 12]
        assert result[0]["images"] == ["small.jpg"]


class TestPackedPositionIds:
    def test_pads_position_ids_for_models_without_multidimensional_rope(self, monkeypatch):
        batch = {
            "input_ids": torch.ones(1, 8, dtype=torch.long),
            "attention_mask": torch.ones(1, 8, dtype=torch.long),
            "labels": torch.ones(1, 8, dtype=torch.long),
            "position_ids": torch.arange(5).unsqueeze(0),
        }
        monkeypatch.setattr(DataCollatorForSeq2Seq, "__call__", lambda self, features: batch)

        plugin = types.SimpleNamespace(
            image_token=None,
            audio_token=None,
            get_mm_inputs=lambda *args, **kwargs: {},
        )
        collator = MultiModalDataCollatorForSeq2Seq(
            tokenizer=types.SimpleNamespace(padding_side="right", pad_token_id=0),
            model=None,
            template=types.SimpleNamespace(mm_plugin=plugin),
        )
        result = collator([
            {
                "input_ids": [1, 2, 3, 4, 5],
                "attention_mask": [1, 1, 1, 1, 1],
                "labels": [1, 2, 3, 4, 5],
                "position_ids": [0, 1, 2, 3, 4],
            }
        ])

        assert result["position_ids"].shape == result["input_ids"].shape
        assert result["position_ids"].tolist() == [[0, 1, 2, 3, 4, 0, 0, 0]]


class TestFixMistralRegexArgument:
    """``load_tokenizer`` reads this through ``getattr(..., False)``, so the default must stay falsy."""

    def test_defaults_to_false(self):
        assert ProcessorArguments(model_name_or_path=".").fix_mistral_regex is False

    def test_can_be_enabled(self):
        assert ProcessorArguments(model_name_or_path=".", fix_mistral_regex=True).fix_mistral_regex is True


class TestFixMistralRegexPassThrough:
    """The argument only matters if ``load_tokenizer`` forwards it to ``AutoTokenizer.from_pretrained``.

    The three ``Auto*`` loaders are replaced so the check needs no tokenizer files on disk; the
    recorded kwargs are what a real ``from_pretrained`` would receive.
    """

    @staticmethod
    def _captured_kwargs(monkeypatch, **processor_args):
        seen = {}

        class _StubAuto:
            @staticmethod
            def from_pretrained(path, **kwargs):
                seen.update(kwargs)
                return object()

        monkeypatch.setattr(convert, "AutoConfig", _StubAuto)
        monkeypatch.setattr(convert, "AutoTokenizer", _StubAuto)

        class _NoProcessor:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                raise OSError("no processor")

        monkeypatch.setattr(convert, "AutoProcessor", _NoProcessor)
        load_tokenizer(ProcessorArguments(model_name_or_path=".", **processor_args))
        return seen

    def test_absent_when_disabled(self, monkeypatch):
        assert "fix_mistral_regex" not in self._captured_kwargs(monkeypatch)

    def test_forwarded_when_enabled(self, monkeypatch):
        assert self._captured_kwargs(monkeypatch, fix_mistral_regex=True)["fix_mistral_regex"] is True
