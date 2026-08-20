#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_NAME="${IMAGE_NAME:-dgx-spark-benchs}"
if [[ $# -lt 4 || "$1" != "--output" ]]; then echo "Usage: $0 --output <empty-output-directory> -- <ncu command and arguments>"; exit 2; fi
OUTPUT_DIR="$2"; shift 2
if [[ "$1" != "--" ]]; then echo "ERROR: missing -- before ncu command" >&2; exit 2; fi
shift
if [[ "${OUTPUT_DIR}" != /* ]]; then OUTPUT_DIR="${PROJECT_ROOT}/${OUTPUT_DIR}"; fi
mkdir -p "${OUTPUT_DIR}"
if [[ -n "$(find "${OUTPUT_DIR}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then echo "ERROR: output directory must be empty: ${OUTPUT_DIR}" >&2; exit 1; fi
IMAGE_ID="$(docker image inspect --format '{{.Id}}' "${IMAGE_NAME}")"
docker run --rm --gpus all --cap-add=SYS_ADMIN --env "HOST_UID=$(id -u)" --env "HOST_GID=$(id -g)" --env "CONTAINER_IMAGE_NAME=${IMAGE_NAME}" --env "CONTAINER_IMAGE_ID=${IMAGE_ID}" --mount "type=bind,src=${OUTPUT_DIR},dst=/output" "${IMAGE_NAME}" profile "$@"
