# Android On-Device Benchmark Harness (`android/benchmark`)

Config-driven benchmark app (`app/src/main/assets/benchmark_config.json`) supporting ONNX Runtime (`cpu`, `nnapi`), LiteRT (`cpu`, `nnapi`), Sherpa-ONNX keyword spotter encoder, ML Kit Barcode & Text, battery gate (`>= 50%`), 3-run repetition stats, and 5-minute sustained thermal logging.

## SDD Section 13 Latency Event Definitions

Every latency metric written by `BenchmarkHarness` and the runners follows exact boundaries:

| Runner | Start Event (`t0 = System.nanoTime()`) | End Event (`t1 = System.nanoTime()`) | Excluded Overhead |
|---|---|---|---|
| `OnnxRunner` | Pre-allocated `OnnxTensor` ready immediately before `session.run(feed)` | Immediately after `session.run(feed).close()` returns | Model file copy, `OrtEnvironment` / `OrtSession` initialization, `warmupRuns` (`3`) |
| `LiteRtRunner` | Rewound `ByteBuffer` inputs/outputs immediately before `interp.runForMultipleInputsOutputs(...)` | Immediately after `interp.runForMultipleInputsOutputs(...)` returns | Model load, buffer allocation, `warmupRuns` (`3`) |
| `SherpaKwsRunner` | Pre-allocated mel-frame `OnnxTensor` (`[1, 45, 80]`) before `session.run(feed)` | Immediately after `session.run(feed).close()` returns | Audio PCM capture, STFT feature extraction, full transducer beam search (requires `sherpa-onnx` AAR for end-to-end streaming decode) |
| `MlKitBarcodeRunner` / `MlKitTextRunner` | Immediately before `Tasks.await(client.process(input))` after `InputImage.fromBitmap(bmp, 0)` | Immediately after `Tasks.await(...)` returns decoded results | Disk JPEG decode, `BitmapFactory`, `warmupRuns` (`3`) |

## Controls & Gates

- **Battery Gate (`BatteryGate.canStart`):** Refuses to start below `minBatteryPct` (`50%`) and writes `"status": "refused_low_battery"` to `benchmark_report.json`.
- **Charging & Thermal State:** Records `batteryPct`, `isCharging`, `tempC`, and Android `PowerManager.currentThermalStatus` before and after every run.
- **Repetitions (`3`):** Executes each model/delegate `repetitions` (`3`) times and reports `repeatMedianMs` plus `repeatSpreadMs` (`max - min` across run medians).
- **Sustained Mode:** Loops `dfine_small_int8` for `300s` (`5 min`), recording rolling `p50Ms`, `p95Ms`, `tempC`, `thermalStatus`, and `batteryPct` every `10s`.

## For teammates

Benchmark numbers must come from the **release build only** (`app-release.apk`). The APK targets `arm64-v8a` only, so very old 32-bit phones are not supported.

1. Enable USB debugging on your Android phone and connect it to your laptop.
2. Install the release APK on your phone (`adb install -r android/benchmark/app/build/outputs/apk/release/app-release.apk`, or copy the release APK and install it directly on the phone).
3. From the repository root, check what models are ready and push them to the phone:

```bash
python tools/push_benchmark_models.py --list
python tools/push_benchmark_models.py --skip-missing
```

4. Make sure the phone battery is at least `50%`, open the **Blind Assistant Benchmark** app, and run the benchmark.
5. When the run finishes, pull the report and name it with your phone model:

```bash
adb pull /sdcard/Android/data/com.blindassistant.benchmark/files/benchmark_report.json benchmark_<phone_model>.json
```

6. Send `benchmark_<phone_model>.json` to the team.
