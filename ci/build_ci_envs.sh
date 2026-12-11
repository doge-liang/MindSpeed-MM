#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../docker"

# One 910b CI image for 26.2.0, 26.3.0 and master.
# Per-branch packages are configured in docker/scripts/ci/ci_versions.json.
BASE_IMAGE="swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.0-910b-openeuler24.03-py3.12"
TORCH_VERSION="2.10.0"
TORCH_NPU_VERSION="2.10.0.post7"
MINDSPEED_MM_VERSION="26.2.0"
PYTHON_VERSION="3.12"

exec bash build.sh \
    --base-image "$BASE_IMAGE" \
    --torch-version "$TORCH_VERSION" \
    --torch-npu-version "$TORCH_NPU_VERSION" \
    -v "$MINDSPEED_MM_VERSION" \
    --python-version "$PYTHON_VERSION" \
    --build-ci "$@"
