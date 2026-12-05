#!/usr/bin/env bash
set -euo pipefail

# Heavy GPU Evaluation Script for Blind Assistant Phase 2 Closeout
# Run on Google Colab (T4 / L4 / A100) or Kaggle GPU (>= 16 GB VRAM, CUDA sm_75+).
# Note: Local workstation GTX 970M (sm_52, 3 GB VRAM) is unsupported by PyTorch 2.x CUDA.

OUT_DIR="${1:-gpu_eval_exports}"
mkdir -p "$OUT_DIR"

echo "=== GPU Check ==="
python -c "import torch; print('cuda:', torch.cuda.is_available(), 'device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"

echo "=== 1. Whisper Large V3 Turbo on egyptian_asr (60 clips) ==="
python -m src.evaluation \
  --model whisper-large-v3-turbo \
  --testset egyptian_asr \
  --condition "cloud GPU (Colab/Kaggle), clean broadcast audio" \
  --output-dir "$OUT_DIR/whisper-large-v3-turbo_egyptian_asr" \
  --track

echo "=== 2. Whisper Large V3 Arabic (MightyStudent) on egyptian_asr (60 clips) ==="
python -m src.evaluation \
  --model whisper-large-v3-arabic \
  --testset egyptian_asr \
  --condition "cloud GPU (Colab/Kaggle), clean broadcast audio" \
  --output-dir "$OUT_DIR/whisper-large-v3-arabic_egyptian_asr" \
  --track

echo "=== 3. Export portable JSONs for import-result ==="
python - << 'PY'
import json
from pathlib import Path
from transformers import pipeline
import torch
from PIL import Image

out_dir = Path("gpu_eval_exports")
device = 0 if torch.cuda.is_available() else -1
dtype = torch.float16 if torch.cuda.is_available() else torch.float32

# Qari-OCR v0.3 and PaddleOCR-VL on ocr_eval (120 crops)
ocr_manifest = json.loads(Path("data/eval/ocr_eval/manifest.json").read_text(encoding="utf-8"))
vlm_models = [
    ("qari-ocr-v0.3", "NAMAA-Space/Qari-OCR-v0.3-VL-2B-Instruct", "Read the text in this image accurately without extra commentary."),
    ("paddleocr-vl", "PaddlePaddle/PaddleOCR-VL", "OCR:"),
]

from transformers import AutoModelForImageTextToText, AutoProcessor
import time

for name, model_id, prompt in vlm_models:
    print(f"Running {name} ({model_id})...")
    proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype, device_map="auto", trust_remote_code=True)
    model.eval()
    rows = []
    for item in ocr_manifest["samples"]:
        img = Image.open(Path("data/eval/ocr_eval") / item["file"]).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text_in = proc.apply_chat_template(msgs, add_generation_prompt=True)
        inputs = proc(text=[text_in], images=[img], return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = model.generate(**inputs, max_new_tokens=64)
        sec = time.perf_counter() - t0
        gen = out_ids[0][inputs["input_ids"].shape[1]:]
        pred = proc.decode(gen, skip_special_tokens=True).strip()
        rows.append({
            "id": item["id"],
            "reference": item["reference"],
            "output": pred,
            "seconds": sec,
            "metadata": {"language": item.get("language", "")},
        })
    export_path = out_dir / f"{name}_ocr_eval_import.json"
    export_path.write_text(json.dumps({
        "model": name,
        "testset": "ocr_eval",
        "task": "ocr",
        "condition": f"cloud GPU ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})",
        "model_version": model_id,
        "runtime_version": f"transformers=={__import__('transformers').__version__}",
        "rows": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {export_path}")
PY

echo "Done. Copy $OUT_DIR/*_import.json back to repo and run:"
echo "  python -m src.evaluation import-result <file.json> --slice-by language --track"
