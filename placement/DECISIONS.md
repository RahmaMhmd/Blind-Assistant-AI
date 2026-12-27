| Feature | Status | Primary | Fallback | Confirm in |
|---|---|---|---|---|
| currency_recognition | tentative | mobilenetv3-large-egp-fp16 (local, Apache-2.0, 8.05 MB) | dfine-small-egp-currency-int8 (cloud, Apache-2.0, 36.43 MB) | P5-12 |
| depth_estimation | tentative | depth-anything-v2-small (local, Apache-2.0, 94.6 MB) | depth-anything-v2-small-cloud (cloud, Apache-2.0, 94.6 MB) | P6-10 |
| image_quality | tentative | opencv-laplacian-brightness (local, Apache-2.0, 0.0 MB) | mobilenetv3-quality-classifier (local, BSD-3-Clause, 9.8 MB) | P4-08 |
| keyword_spotter | tentative | sherpa-onnx-kws (local, not verified, 5.0 MB) | - | P3-10 |
| object_detection | tentative | dfine-small-int8 (local, Apache-2.0, 36.43 MB) | rtdetrv2-r18-cloud (cloud, Apache-2.0, 46.6 MB) | P5-09 |
| object_tracking | tentative | botsort-cmc-orb (local, MIT, 0.0 MB) | bytetrack (local, MIT, 0.0 MB) | P6-11 |
| obstacle_detection | tentative | efficientdet-lite0-int8 (local, Apache-2.0, 4.39 MB) | dfine-small-obstacles-int8 (local, Apache-2.0, 36.43 MB) | P6-09 |
| ocr | tentative | qwen3.5-9b (cloud, Apache-2.0, ?) | paddleocr-vl (cloud, Apache-2.0, 2045.0 MB) | P4-10 |
| ocr_offline | tentative | paddleocr-ppocrv5-arabic-mobile (local, Apache-2.0, 12.8 MB) | - | P4-09 |
| qr_barcode | tentative | zxing-cpp (local, Apache-2.0, 1.1 MB) | ml-kit-barcode-scanning (local, Google APIs Terms of Service, 2.4 MB) | P7-09 |
| scene_description | tentative | qwen3.5-9b (cloud, Apache-2.0, ?) | internvl3.5-8b (cloud, Apache-2.0, 16266.6 MB) | P5-10 |
| speech_recognition | tentative | omnilingual-asr-ctc-300m-int8 (local, Apache-2.0, 348.43 MB) | whisper-large-v3-turbo (cloud, MIT, 776.34 MB) | P3-09 |
| visual_question | tentative | qwen3.5-9b (cloud, Apache-2.0, ?) | - | - |
| voice_activity | tentative | silero-vad (local, MIT, 0.61 MB) | - | P3-10 |
| voice_command | tentative | voice-intents-classifier (local, team owned, project license not set, 0.78 MB) | camelbert-da-intent (cloud, Apache-2.0, 418.5 MB) | P3-11 |

Considered

- currency_recognition: mobilenetv3-large-egp-int8 deferred - All INT8 PTQ (max 95.03 pct val, 11.76 pt class drop), PyTorch FX QAT (60.87 pct), and dynamic INT8 (47.20 pct) failed W3 rule; prior full-QDQ scored 82.93 pct on currency_test
- currency_recognition: yolov8-currency rejected - AGPL-3.0 license blocks commercial shipping
- depth_estimation: apple-depth-pro deferred - 1B params too heavy and custom Apple license unconfirmed
- image_quality: pyiqa-musiq-maniqa research_only - cloud comparison only and not inside the app
- object_detection: yolo11-yolo26 rejected - AGPL-3.0 license blocks commercial shipping
- object_detection: rf-detr deferred - check phone speed after rtdetrv2 and dfine
- object_tracking: cotracker3 research_only - CC-BY-NC-4.0 blocks commercial use
- obstacle_detection: ssd-mobilenetv2 deferred - lower accuracy than efficientdet lite0
- ocr: tesseract-5 baseline - baseline for CER and WER. the service also runs it on the cpu as the small reader that checks letters and numbers. the Dockerfile downloads its data files
- ocr: qari-ocr deferred - 2B model on Qwen2-VL with Apache-2.0 verified on NAMAA-Space/Qari-OCR-0.1-VL-2B-Instruct. second cloud candidate to compare on our data
- ocr: baseer research_only - 3B model on Qwen2.5-VL-3B. base repo is gated and public variant Misraj/Baseer__Nakba is CC-BY-NC-SA-4.0 non-commercial
- ocr: surya research_only - 650M model. code is Apache-2.0 and weights use modified AI Pubs OpenRAIL-M v0.1 with a 5M USD annual revenue or funding cap
- ocr_offline: ml-kit-text-recognition-v2 deferred - scored 83.3 pct on 60 English crops and 0.0 pct on 60 Arabic crops on Xiaomi requires SDD update from ML Kit to PaddleOCR
- qr_barcode: opencv-qrcode-detector deferred - scored 45.45 pct QR and 11.43 pct barcode on locked set
- scene_description: qwen2.5-vl-7b-instruct deferred - primary until 2026-12-23 then replaced by qwen3.5-9b which the router already serves
- scene_description: moondream2 baseline - Apache-2.0 1.9B small fast VLM baseline
- scene_description: florence-2-large deferred - MIT weak Arabic output
- scene_description: smolvlm2-500m deferred - Apache-2.0 too small for good Arabic descriptions
- speech_recognition: whisper-large-v3-arabic rejected - MightyStudent Egyptian fine tune rejected due to poor results on team command tests and overlap with ArabicSpeech/MGB-3 test split (dataset license not verified)
- speech_recognition: whisper-small-eg baseline - Apache-2.0 241.7M params scored 0.5676 WER on MGB-3 CPU too high for production
- speech_recognition: mms-1b-all rejected - CC-BY-NC-4.0 blocks commercial use
- speech_recognition: canary-1b rejected - CC-BY-NC-4.0 blocks commercial use
- visual_question: qwen2.5-vl-7b-instruct deferred - not picked because the router already serves qwen3.5-9b
- visual_question: gemma-4-e4b deferred - DEC-router-01 reports strong over refusal on photo questions
- voice_command: qwen3-1.7b-instruct deferred - Apache-2.0 2.0B SLM deferred behind on-device voice-intents classifier
- voice_command: gliner-multi-v2.1 baseline - Apache-2.0 zero shot slot baseline before fine tuning
- voice_command: marbert-v2 deferred - license tag not confirmed on Hugging Face card
