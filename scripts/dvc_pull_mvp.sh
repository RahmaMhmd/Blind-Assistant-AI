#!/usr/bin/env bash
set -euo pipefail

# Pull MVP DVC targets one by one to avoid Google Drive API 400 errors on multi-target queries.
DVC="${DVC:-.venv/bin/dvc}"
TARGETS=(
  models/vad/silero_vad.onnx.dvc
  data/eval/currency_test.dvc
  models/litert.dvc
  models/onnx_fp16.dvc
  models/onnx_int8.dvc
  models/checkpoints/mobilenetv3_large_egp.pth.dvc
  data/calibration.dvc
  data/calib_currency.dvc
  data/eval/audio_test.dvc
  data/eval/image_test.dvc
  data/eval/egyptian_asr.dvc
  data/eval/speech_mgb3_test.dvc
  data/eval/coco_det.dvc
  data/eval/ocr_eval.dvc
  data/raw/image-quality.dvc
  data/raw/ocr-text.dvc
  data/raw/qr-barcode.dvc
)

for target in "${TARGETS[@]}"; do
  echo "=== dvc pull $target ==="
  "$DVC" pull -j 4 "$target"
done
