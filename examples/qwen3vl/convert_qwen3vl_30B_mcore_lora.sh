#!/bin/bash
set -eo pipefail

# Adjust the path to match your CANN installation.
source /usr/local/Ascend/cann/set_env.sh
set -u

: "${HF_MODEL_DIR:?Set HF_MODEL_DIR to Qwen3-VL-30B-A3B-Instruct}"
: "${MM_CKPT_DIR:?Set MM_CKPT_DIR to the conversion output directory}"

mm-convert Qwen3VLMegatronConverter hf_to_mm \
  --cfg.mm_dir "${MM_CKPT_DIR}" \
  --cfg.hf_config.hf_dir "${HF_MODEL_DIR}" \
  --cfg.parallel_config.llm_pp_layers '[[20,28]]' \
  --cfg.parallel_config.vit_pp_layers '[[27,0]]' \
  --cfg.parallel_config.tp_size 1 \
  --cfg.parallel_config.ep_size 2 \
  --cfg.common_model_config.moe_grouped_gemm true
