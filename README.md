# Blind Assistant AI

Backend inference service, evaluation harness, INT8 quantization pipeline, dataset CLI, placement manifest, and Android phone benchmark harness.

## 1. Environment Setup

Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Split files are also available (`requirements-service.txt`, `requirements-vision.txt`, `requirements-test.txt`, `requirements-eval.txt`).

## 2. Service and Tests

Run the FastAPI service (sample handlers except OCR and scene description; `requirements-vision.txt` and `paddleocr` join Docker in `P4-10`):

```bash
python -m src.service
uvicorn src.service.main:app --reload
```

Scene description is a real handler. It needs a vLLM server with `Qwen/Qwen3.5-9B` in fp8 and thinking off, the same setup as `qw-9b` in `router_bench`. Do not start the server with `--structured-outputs-config` and `disable_any_whitespace`, because it breaks page reading. The scene request sends its own grammar. Set `AI_SCENE_VLM_BASE_URL` to its address. When the server is down the service answers `ERR_SERVICE_UNAVAILABLE` and never a sample. The prompt is `configs/scene/prompt.txt`, the second look at dangers is `configs/scene/danger.txt`, the Egyptian words are `configs/scene/words.json` and the human scoring sheet is `configs/scene/rubric.yaml`. `status` is the real signal in the reply and `confidence` only mirrors it because the model gives no score.

Reading text (OCR) uses the same vLLM server and model. Set `AI_OCR_VLM_BASE_URL` to turn it on. When it is empty the service keeps the sample answer and logs one line about it. `AI_OCR_ENGINE=layout` runs PaddleOCR-VL instead. The prompt is `configs/ocr/prompt.txt` and the hint from the small reader is `configs/ocr/hint.txt`. After a change run `sha256sum prompt.txt > prompt.sha256` or `sha256sum hint.txt > hint.sha256` in that folder, or the service will not start. `confidence` is always 1 because the model gives no score. The small reader is Tesseract on the CPU. It checks letters and numbers, and a number that it did not see is said as not sure. Install it with `sudo apt-get install -y tesseract-ocr` and set `AI_OCR_LETTERS_DATA` to the folder of its data files (`models/ocr/README.md`). The Docker image downloads the same files when it is built and sets the path itself.

Both features were run on the real model on a Colab L4 GPU. The results and the known limits are in the notes of `placement/features/scene_description.json` and `placement/features/ocr.json`. For scenes one human rater of two is done, with 1 hard fail in 20 photos (missed knives), so the goal of 0 is not met. The human scores for reading text are in progress. The tests use a fake server.

Run the test suite:

```bash
pytest -q
```

## 3. Training

```bash
python -m src.training currency-calib
python -m src.training currency
python -m src.training intent-data --csv data/templates/voice_intents_template.csv
python -m src.training intent --train data/intent/train.jsonl
```

## 4. Data, Evaluation, Quantization, and Placement

```bash
python -m data_tools check ocr-text
python -m src.evaluation --model paddleocr-arabic-rec --testset ocr_eval --track
python -m src.quantization calibrate
python -m src.quantization export --model dfine_small
python -m src.quantization quantize --model dfine_small
python -m src.quantization benchmark --model dfine_small --track
python -m src.placement build
python -m src.placement check
```

## 5. Android Benchmark, MLflow UI, DVC, and Voice Models

```bash
cd android/benchmark && ./gradlew test
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Pull DVC targets one at a time (`dvc pull data/eval/x.dvc`), because pulling many targets in a single call hits a Google Drive 400 error. To pull all MVP targets one by one, run:

```bash
./scripts/dvc_pull_mvp.sh
```

Public voice models (`omnilingual-asr-ctc-300m-int8`, `whisper-large-v3-turbo`) and the public `voice-commands` seed dataset (`MAdel121/arabic-egy-cleaned`, license not verified, internal testing only) are not pushed to the GDrive DVC remote. Download and verify them from their pinned sources (`configs/model_downloads.yaml`):

```bash
python tools/fetch_voice_models.py
python tools/fetch_voice_models.py --verify-only
```

## 6. Backlog Scope and Caveats

- Official Phase 2 tasks span `P2-01` through `P2-16`; `P2-17` and `P2-18` are Phase 2 closeout extensions, while `OcrHandler` (`P4-10`), `imagequality` (`P4-08`), and QR tests (`P7-09`) are early pre-work.
- See `placement/SDD_ALIGNMENT.md` for SDD deviations (`PaddleOCR` vs `ML Kit`, `ZXing` safety, `1.5s` timeout risk) and dataset caveats (seed data limits, single-device Xiaomi baseline, currency student collection license blocker).

## Router and OCR bench

router_bench tests vision language models for routing user questions to app features or direct answers

ocr_bench compares OCR engines and vision language models on text reading datasets

Run both test suites with

```bash
pytest -q tests/router_bench tests/ocr_bench
```
