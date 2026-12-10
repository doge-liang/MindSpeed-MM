# Copyright 2026 Huawei Technologies Co., Ltd.
# Copyright 2025 HuggingFace Inc. team. All rights reserved.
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

"""Mistral3 model adapter for FSDP2 training."""

import types
from itertools import accumulate
from typing import Optional, Union

import torch
from transformers import Mistral3ForConditionalGeneration
from transformers.cache_utils import Cache
from transformers.models.mistral3.modeling_mistral3 import Mistral3CausalLMOutputWithPast
from transformers.models.pixtral.modeling_pixtral import apply_rotary_pos_emb
from transformers.utils import can_return_tuple

from mindspeed_mm.fsdp.distributed.context_parallel.communication import (
    gather_forward_split_backward,
    split_forward_gather_backward_with_cp,
)
from mindspeed_mm.fsdp.distributed.parallel_state import (
    get_parallel_state,
    is_parallel_state_initialized,
)
from mindspeed_mm.fsdp.utils.device import IS_NPU_AVAILABLE
from mindspeed_mm.fsdp.utils.register import model_register

if IS_NPU_AVAILABLE:
    import torch_npu


def _npu_pixtral_vision_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scaling: float,
    dropout: float,
    seq_ends: Optional[list[int]] = None,
) -> torch.Tensor:
    """Compute local NPU flash attention for replicated Pixtral vision sequences.

    Inputs use BNSD shape ``(1, num_heads, seq_len, head_dim)``; returns
    ``(1, seq_len, num_heads, head_dim)`` as expected by ``PixtralAttention``.
    """
    num_heads = query.shape[1]
    keep_prob = 1.0 - dropout
    if seq_ends is not None and len(seq_ends) > 1:
        q = query.transpose(1, 2).squeeze(0)
        k = key.transpose(1, 2).squeeze(0)
        v = value.transpose(1, 2).squeeze(0)
        attn_output = torch_npu.npu_fusion_attention(
            q,
            k,
            v,
            num_heads,
            "TND",
            pse=None,
            padding_mask=None,
            atten_mask=None,
            actual_seq_qlen=seq_ends,
            actual_seq_kvlen=seq_ends,
            scale=scaling,
            keep_prob=keep_prob,
            inner_precise=0,
            sparse_mode=0,
        )[0]
        return attn_output.unsqueeze(0)

    attn_output = torch_npu.npu_fusion_attention(
        query,
        key,
        value,
        num_heads,
        "BNSD",
        pse=None,
        padding_mask=None,
        atten_mask=None,
        scale=scaling,
        keep_prob=keep_prob,
        inner_precise=0,
        sparse_mode=0,
    )[0]
    return attn_output.transpose(1, 2)


def _bind_pixtral_vision_attention(attention) -> None:
    """Bind local NPU fused attention onto a ``PixtralAttention`` instance.

    The vision tower is replicated across CP ranks while the language decoder
    splits the merged sequence. Running NPU fused attention directly in the
    model layer keeps per-image TND isolation and avoids touching shared
    ``flash_attn.py`` context-parallel dispatch.
    """
    orig_forward = attention.forward

    def _forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        output_attentions: Optional[bool] = False,
        vision_seq_ends: Optional[list[int]] = None,
        **kwargs,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if (
            not IS_NPU_AVAILABLE
            or self.config._attn_implementation not in ("flash_attention_2", "flash_attention_3")
            or output_attentions
            or hidden_states.dtype not in (torch.float16, torch.bfloat16)
        ):
            return orig_forward(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                output_attentions=output_attentions,
                **kwargs,
            )

        batch_size, patches, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states).view(batch_size, patches, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(batch_size, patches, self.num_heads, self.head_dim).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(batch_size, patches, self.num_heads, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=0)

        dropout = 0.0 if not self.training else self.dropout
        attn_output = _npu_pixtral_vision_attention(
            query_states,
            key_states,
            value_states,
            scaling=self.scaling,
            dropout=dropout,
            seq_ends=vision_seq_ends,
        )
        attn_output = attn_output.reshape(batch_size, patches, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, None

    attention.forward = types.MethodType(_forward, attention)


def _prepare_vision_attention(module, args, kwargs):
    """Compute per-image cumulative patch ends for Pixtral vision attention."""
    if module.config._attn_implementation not in ("flash_attention_2", "flash_attention_3"):
        return args, kwargs
    pixel_values = args[0] if args else kwargs["pixel_values"]
    image_sizes = args[1] if len(args) > 1 else kwargs.get("image_sizes")
    if image_sizes is None:
        image_sizes = [pixel_values.shape[-2:]] * pixel_values.shape[0]
    if isinstance(image_sizes, torch.Tensor):
        image_sizes = image_sizes.tolist()
    lengths = [
        (int(height) // module.patch_size) * (int(width) // module.patch_size)
        for height, width in image_sizes
    ]
    kwargs = dict(kwargs)
    kwargs["vision_seq_ends"] = list(accumulate(lengths))
    return args, kwargs


def _context_parallel_enabled() -> bool:
    """Whether this step must split the sequence across context-parallel ranks."""
    if not is_parallel_state_initialized():
        return False
    return get_parallel_state().is_cp_enable()


def _validate_dense_attention_mask(attention_mask):
    """Reject masks that the NPU/CP dense causal path cannot preserve."""
    if attention_mask is None:
        return
    if attention_mask.ndim != 2:
        raise ValueError("Mistral3 FSDP2 Flash Attention and CP require a 2D right-padding attention mask.")
    # Read both validation results together, avoiding two device-to-host synchronizations.
    invalid_values, invalid_padding = torch.stack((
        ((attention_mask != 0) & (attention_mask != 1)).any(),
        ((attention_mask[:, 1:] != 0) & (attention_mask[:, :-1] == 0)).any(),
    )).cpu().tolist()
    if invalid_values:
        raise ValueError(
            "Mistral3 FSDP2 Flash Attention and CP do not support neat_packing. "
            "Use packing=False when sample isolation is required."
        )
    if invalid_padding:
        raise ValueError("Mistral3 FSDP2 Flash Attention and CP support right padding only.")


def _disable_kv_cache(config) -> None:
    """Disable KV caching across outer and text configs for FSDP2/recompute."""
    config.use_cache = False
    text_config = getattr(config, "text_config", None)
    if text_config is not None:
        text_config.use_cache = False


@model_register.register("mistral3")
class Mistral3ForConditionalGenerationFSDP(Mistral3ForConditionalGeneration):
    """Register the Transformers Mistral3 model for FSDP2 training."""

    def __init__(self, config):
        _disable_kv_cache(config)
        super().__init__(config)
        for layer in self.model.vision_tower.transformer.layers:
            _bind_pixtral_vision_attention(layer.attention)
        self.model.vision_tower.register_forward_pre_hook(_prepare_vision_attention, with_kwargs=True)

    @staticmethod
    def overwrite_transformer_config(transformer_config, model_args, feature_args=None):
        _disable_kv_cache(transformer_config)
        return transformer_config

    @classmethod
    def _from_config(cls, config, **kwargs):
        _disable_kv_cache(config)
        return super()._from_config(config, **kwargs)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        image_sizes: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Union[tuple, Mistral3CausalLMOutputWithPast]:
        """Use the Transformers implementation unless an FSDP2 feature requires adaptation."""
        context_parallel = _context_parallel_enabled()
        text_config = self.config.text_config
        if context_parallel or getattr(text_config, "_attn_implementation", None) in (
            "flash_attention_2", "flash_attention_3"
        ):
            _validate_dense_attention_mask(attention_mask)
        chunk_loss_enabled = (
            getattr(self, "enable_chunk_loss", False)
            or getattr(self, "enable_dynamic_chunk_loss", False)
        )
        if not chunk_loss_enabled and not context_parallel:
            forward = super().forward
        else:
            forward = self._feature_forward

        return forward(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
            logits_to_keep=logits_to_keep,
            image_sizes=image_sizes,
            **kwargs,
        )

    @can_return_tuple
    def _feature_forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        image_sizes: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Union[tuple, Mistral3CausalLMOutputWithPast]:
        """Run the adapted forward pass for chunked loss or context parallelism."""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )

        if not _context_parallel_enabled():
            outputs = self.model(
                input_ids=input_ids,
                pixel_values=pixel_values,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=True,
                cache_position=cache_position,
                image_sizes=image_sizes,
                **kwargs,
            )
            image_hidden_states = outputs.image_hidden_states
        else:
            outputs, image_hidden_states = self._context_parallel_model_forward(
                input_ids=input_ids,
                pixel_values=pixel_values,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                cache_position=cache_position,
                image_sizes=image_sizes,
                **kwargs,
            )

        hidden_states = outputs[0]
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        chunk_loss_enabled = (
            getattr(self, "enable_chunk_loss", False)
            or getattr(self, "enable_dynamic_chunk_loss", False)
        )
        if chunk_loss_enabled:
            logits = None
            loss = self.lm_head(hidden_states[:, slice_indices, :], self.loss_function, labels)
        else:
            logits = self.lm_head(hidden_states[:, slice_indices, :])
            loss = None
            if labels is not None:
                loss = self.loss_function(
                    logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size, **kwargs
                )

        if loss is not None and _context_parallel_enabled():
            ps = get_parallel_state()
            loss = gather_forward_split_backward(loss.unsqueeze(0), ps.get_cp_group(), dim=0).sum()

        return Mistral3CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=image_hidden_states,
        )

    def _context_parallel_model_forward(
        self,
        input_ids=None,
        pixel_values=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        cache_position=None,
        image_sizes=None,
        **kwargs,
    ):
        """``Mistral3Model.forward`` with the sequence split across CP ranks before the decoder.

        The embedding and image-merge steps are upstream's own methods; only the split is added, in the
        one place ``Mistral3Model.forward`` gives no hook for. Splitting must happen after the image
        placeholders are filled in, because the merge indexes the full sequence.
        """
        model = self.model
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = model.get_input_embeddings()(input_ids)

        image_features = None
        if pixel_values is not None:
            image_features = model.get_image_features(
                pixel_values=pixel_values,
                vision_feature_layer=self.config.vision_feature_layer,
                image_sizes=image_sizes,
            )
            image_features = torch.cat(image_features, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            special_image_mask = model.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_features
            )
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)

        total_seq_len = inputs_embeds.shape[1]
        if cache_position is None:
            cache_position = torch.arange(total_seq_len, device=inputs_embeds.device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        inputs_embeds = split_forward_gather_backward_with_cp(inputs_embeds, dim=1)
        position_ids = split_forward_gather_backward_with_cp(position_ids, dim=position_ids.dim() - 1)
        cache_position = split_forward_gather_backward_with_cp(
            cache_position.unsqueeze(0), dim=1
        ).squeeze(0)

        attention_mask = None

        outputs = model.language_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            cache_position=cache_position,
            total_seq_len=total_seq_len,
            **kwargs,
        )
        return outputs, image_features
