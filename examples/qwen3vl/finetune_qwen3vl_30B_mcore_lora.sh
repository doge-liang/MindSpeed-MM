#!/bin/bash
set -eo pipefail

# Adjust the path to match your CANN installation.
source /usr/local/Ascend/cann/set_env.sh
set -u

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MINDSPEED_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "${MINDSPEED_ROOT}"

CONFIG_PATH=examples/qwen3vl/qwen3vl_mcore_lora_sft_30B.yaml
LOG_DIR=${LOG_DIR:-logs/qwen3vl-mcore-lora}
NPUS_PER_NODE=${NPUS_PER_NODE:-4}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-6000}

export CUDA_DEVICE_MAX_CONNECTIONS=1
export ASCEND_SLOG_PRINT_TO_STDOUT=0
export ASCEND_GLOBAL_LOG_LEVEL=3
export TASK_QUEUE_ENABLE=2
export COMBINED_ENABLE=1
export CPU_AFFINITY_CONF=1
export HCCL_CONNECT_TIMEOUT=1200
export NPU_ASD_ENABLE=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

python3 -c 'import datasets, peft, yaml' || {
  echo "Activate the MindSpeed-MM training environment before launching LoRA." >&2
  exit 1
}

mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/qwen3vl_30b_mcore_lora_$(date +%Y%m%d_%H%M%S).log"

python3 -m torch.distributed.run \
  --nproc_per_node "${NPUS_PER_NODE}" \
  --nnodes "${NNODES}" \
  --node_rank "${NODE_RANK}" \
  --master_addr "${MASTER_ADDR}" \
  --master_port "${MASTER_PORT}" \
  pretrain_vlm.py \
  "${CONFIG_PATH}" \
  2>&1 | tee "${LOG_FILE}"
