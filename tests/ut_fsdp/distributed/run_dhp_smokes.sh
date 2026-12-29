#!/usr/bin/env bash
# Run four-rank DHP routing, FSDP2 training or real Qwen video validation.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_root"
python="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"

test_dir=tests/ut_fsdp/distributed
case "${1:-cpu}" in
    cpu)
        "$python" -m unittest discover -s "$test_dir" -p 'test_dhp_*.py' -v
        TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$python" -m torch.distributed.run --standalone --nproc-per-node=4 "$test_dir/dhp_text_router_smoke.py"
        ;;
    fsdp-cpu)
        NON_MEGATRON=true TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$python" -m torch.distributed.run --standalone --nproc-per-node=4 \
            "$test_dir/dhp_fsdp2_smoke.py" --device cpu
        ;;
    engine-cpu|engine-npu)
        device="${1#engine-}"
        shift
        export NON_MEGATRON=true
        if [ "$device" = npu ]; then
            export MULTI_STREAM_MEMORY_REUSE="${MULTI_STREAM_MEMORY_REUSE:-2}"
        else
            export TORCH_DEVICE_BACKEND_AUTOLOAD=0
        fi
        "$python" -m torch.distributed.run --standalone --nproc-per-node=4 \
            "$test_dir/dhp_accumulation_smoke.py" --device "$device" "$@"
        ;;
    video-cpu)
        export NON_MEGATRON=true TORCH_DEVICE_BACKEND_AUTOLOAD=0
        "$python" "$test_dir/test_qwen_dhp_video.py" -v
        "$python" "$test_dir/test_qwen3_vl_moe_dhp.py" -v
        "$python" -m torch.distributed.run --standalone --nproc-per-node=4 "$test_dir/dhp_video_router_smoke.py" --device cpu
        "$python" -m torch.distributed.run --standalone --nproc-per-node=4 "$test_dir/dhp_qwen_video_gloo.py"
        "$python" -m torch.distributed.run --standalone --nproc-per-node=3 "$test_dir/dhp_native_spatial_vjp.py"
        ;;
    packing-cpu)
        export NON_MEGATRON=true TORCH_DEVICE_BACKEND_AUTOLOAD=0
        "$python" -m torch.distributed.run --standalone --nproc-per-node=4 "$test_dir/dhp_packed_video_gloo.py"
        "$python" -m torch.distributed.run --standalone --nproc-per-node=4 "$test_dir/dhp_packed_vision_transfer.py"
        "$python" -m torch.distributed.run --standalone --nproc-per-node=4 "$test_dir/dhp_vision_shards_smoke.py"
        ;;
    packing-npu)
        export NON_MEGATRON=true MULTI_STREAM_MEMORY_REUSE="${MULTI_STREAM_MEMORY_REUSE:-2}"
        for workers in 2 3; do
            "$python" -m torch.distributed.run --standalone --nproc-per-node="$workers" "$test_dir/dhp_packed_ring_smoke.py"
        done
        "$python" -m torch.distributed.run --standalone --nproc-per-node=4 "$test_dir/dhp_packed_vision_transfer.py" --device npu
        "$python" -m torch.distributed.run --standalone --nproc-per-node=4 "$test_dir/dhp_vision_shards_smoke.py" --device npu
        ;;
    npu-routing)
        "$python" -m torch.distributed.run --standalone --nproc-per-node=4 "$test_dir/dhp_text_router_smoke.py" --device npu
        ;;
    npu-video-routing)
        NON_MEGATRON=true "$python" -m torch.distributed.run --standalone --nproc-per-node=4 \
            "$test_dir/dhp_video_router_smoke.py" --device npu
        ;;
    npu)
        export NON_MEGATRON=true
        # Match the native Qwen3-VL FSDP2 launcher when running torchrun directly.
        export MULTI_STREAM_MEMORY_REUSE="${MULTI_STREAM_MEMORY_REUSE:-2}"
        "$python" -c 'import torch, torch_npu; from torch.distributed.fsdp import fully_shard; assert torch.npu.device_count() >= 4, "Four visible NPUs are required"'
        "$python" -m torch.distributed.run --standalone --nproc-per-node=4 "$test_dir/dhp_fsdp2_smoke.py" --device npu
        ;;
    *)
        echo "Usage: PYTHON=/path/to/python bash $0 {cpu|fsdp-cpu|npu-routing|npu-video-routing|npu|video-cpu|packing-cpu|packing-npu}" >&2
        echo "       PYTHON=/path/to/python bash $0 {engine-cpu|engine-npu} [--gbs-512]" >&2
        exit 2
        ;;
esac
