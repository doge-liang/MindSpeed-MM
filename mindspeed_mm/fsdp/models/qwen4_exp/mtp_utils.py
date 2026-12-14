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

"""Mask helpers used by the Qwen4Exp generic MTP adapter."""

import copy

from transformers.masking_utils import create_causal_mask


def create_qwen4_exp_mtp_causal_mask(
    config,
    inputs_embeds,
    attention_mask=None,
    cache_position=None,
    past_key_values=None,
    position_ids=None,
    **kwargs,
):
    """Build an explicit additive causal mask required by the QSA indexer."""
    mask_config = copy.copy(config)
    mask_config._attn_implementation = "eager"
    return create_causal_mask(
        config=mask_config,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        position_ids=position_ids,
        allow_is_causal_skip=False,
        **kwargs,
    )
