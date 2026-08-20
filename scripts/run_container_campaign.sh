#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_NAME="${IMAGE_NAME:-dgx-spark-benchs}"
if [[ $# -lt 2 || "$1" != "--output" ]]; then echo "Usage: $0 --output <empty-output-directory> [NAME=VALUE ...]"; exit 2; fi
OUTPUT_DIR="$2"; shift 2
if [[ "${OUTPUT_DIR}" != /* ]]; then OUTPUT_DIR="${PROJECT_ROOT}/${OUTPUT_DIR}"; fi
mkdir -p "${OUTPUT_DIR}"
if [[ -n "$(find "${OUTPUT_DIR}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then echo "ERROR: output directory must be empty: ${OUTPUT_DIR}" >&2; exit 1; fi
DOCKER_ENV=()
for assignment in "$@"; do
    if [[ "${assignment}" != *=* ]]; then echo "ERROR: expected NAME=VALUE, got: ${assignment}" >&2; exit 2; fi
    DOCKER_ENV+=(--env "${assignment}")
done
IMAGE_ID="$(docker image inspect --format '{{.Id}}' "${IMAGE_NAME}")"
docker run --rm --gpus all --env "HOST_UID=$(id -u)" --env "HOST_GID=$(id -g)" --env "CONTAINER_IMAGE_NAME=${IMAGE_NAME}" --env "CONTAINER_IMAGE_ID=${IMAGE_ID}" "${DOCKER_ENV[@]}" --mount "type=bind,src=${OUTPUT_DIR},dst=/output" "${IMAGE_NAME}" campaign
