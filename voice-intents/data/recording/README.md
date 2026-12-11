# Voice Recording Guide (Teammates & Maintainer)

## Part A: For Teammates (Recording a Session)

### 1. Install requirements

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. List available microphones

```bash
python -c "import sounddevice as sd; print(sd.query_devices())"
```

Pick your input mic and make sure it is the OS default input device before recording.

### 3. Record one speaker and one condition

Pick a unique speaker ID (`S02`, `S03`, ...) and one condition (`quiet`, `street`, or `tv`). Run:

```bash
python -m voice_intents record --speaker S02 --condition quiet --device laptop_mic
```

- Press **Enter** to start recording a line, speak naturally in Egyptian Arabic, and press **Enter** again to stop.
- If a warning appears (too quiet, clipped, or too short), press **r** to redo the clip.
- You can quit any time (**q**) and re-run the same command later — it resumes automatically at the first missing clip.
- Total: 130 lines (commands, variants, normal sentences, and near-command sentences).

### 4. Where files are saved

All files go into:

```text
data/recordings/<speaker>_<condition>/
  manifest.csv
  <speaker>_<condition>_R001.wav
  ...
```

Note: `data/recordings/` and `*.wav` are gitignored so personal audio never enters GitHub.

### 5. Zip and send the session folder

```bash
cd data/recordings
zip -r S02_quiet.zip S02_quiet/
```

Send `S02_quiet.zip` privately to the AI lead.

---

## Part B: For Maintainer (When You Receive a Teammate Session)

### 1. Unzip into `data/recordings/`

```bash
unzip S02_quiet.zip -d data/recordings/
```

### 2. Run laptop validation

Point `paths.manifest` in `config/validation.json` to `data/recordings/S02_quiet/manifest.csv` (and update output report paths if keeping S01 separate), then run:

```bash
python -m voice_intents validate
```

Or run the current run-3 model directly against the new manifest:

```bash
python -m voice_intents validate-r3
```

### 3. Push to the phone and run the batch (`adb`)

Connect the phone via USB (`adb devices -l`), battery >= 50%, screen on:

```bash
PHONE_DIR=/sdcard/Android/data/com.example.blind_app/files
adb shell mkdir -p "$PHONE_DIR/s02_quiet"
adb push data/recordings/S02_quiet/*.wav "$PHONE_DIR/s02_quiet/"
```

Push a `batch_config.json` targeting `s02_quiet` (trim mode, 2 threads, `vad_min_speech=0.1`, `vad_min_silence=0.1`, `pad_ms=300`):

```bash
cat <<'EOF' > /tmp/batch_s02.json
{
  "clips_dir": "s02_quiet",
  "model": "v1",
  "batch_mode": "trim",
  "threads": 2,
  "pad_ms": 300,
  "vad_threshold": 0.5,
  "vad_min_speech": 0.1,
  "vad_min_silence": 0.1,
  "id_prefix_strip": "S02_quiet_",
  "output_csv": "s02_quiet_trim_ms01.csv",
  "meta_json": "s02_quiet_meta_trim_ms01.json",
  "auto_run": true
}
EOF
adb push /tmp/batch_s02.json "$PHONE_DIR/batch_config.json"
```

Open the **ASR VAD Spike** screen on the phone to run the batch, then pull the results and score them with the current `build/model.json`:

```bash
adb pull "$PHONE_DIR/s02_quiet_trim_ms01.csv" reports/phone_S02_trim_ms01.csv
adb pull "$PHONE_DIR/s02_quiet_meta_trim_ms01.json" reports/phone_S02_meta_trim_ms01.json
python -m voice_intents manifest --manifest data/recordings/S02_quiet/manifest.csv --transcripts reports/phone_S02_trim_ms01.csv
```
