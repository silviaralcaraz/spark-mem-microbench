#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_NAME="${IMAGE_NAME:-dgx-spark-benchs}"
CUDA_IMAGE="${CUDA_IMAGE:-nvidia/cuda:13.0.0-devel-ubuntu24.04}"
GIT_REVISION="$(git -C "${PROJECT_ROOT}" rev-parse HEAD 2>/dev/null || echo unknown)"
if [[ -n "$(git -C "${PROJECT_ROOT}" status --short 2>/dev/null || true)" ]]; then GIT_DIRTY=true; else GIT_DIRTY=false; fi
echo "Building image: ${IMAGE_NAME}"
echo "CUDA image:    ${CUDA_IMAGE}"
echo "Git revision:  ${GIT_REVISION}"
echo "Git dirty:     ${GIT_DIRTY}"
docker build --file "${PROJECT_ROOT}/containers/Dockerfile.spark" --build-arg "CUDA_IMAGE=${CUDA_IMAGE}" --build-arg "BUILD_GIT_REVISION=${GIT_REVISION}" --build-arg "BUILD_GIT_DIRTY=${GIT_DIRTY}" --tag "${IMAGE_NAME}" "${PROJECT_ROOT}"
