#!/usr/bin/env bash
set -euo pipefail

TARGETS=(
  "models/onnx_fp32.dvc"
  "data/noise.dvc"
  "data/raw/currency.dvc"
)

for target in "${TARGETS[@]}"; do
  echo "=== Pushing $target ==="
  for attempt in 1 2 3 4 5; do
    if .venv/bin/dvc push -j 4 "$target"; then
      echo "OK: $target"
      break
    fi
    echo "Attempt $attempt failed for $target, retrying in 10s..."
    sleep 10
  done
done

.venv/bin/dvc status -c "${TARGETS[@]}"
