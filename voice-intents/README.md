# Voice Intents Recording Tool

Command-line tool for recording Egyptian Arabic voice command datasets for `voice-intents`.

## Install

```bash
cd voice-intents
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Start a recording session

Choose a unique `--speaker` ID (for example `S02`) and `--condition` (`quiet`, `street`, or `tv`):

```bash
python -m voice_intents record --speaker S02 --condition quiet --device laptop_mic
```

Press **Enter** to start recording a phrase, speak naturally, and press **Enter** to stop. Press **r** to redo a clip or **q** to quit and resume later. See `data/recording/README.md` for full details.

## Where recordings are saved

Recordings and the session manifest are saved under:

```text
data/recordings/<speaker>_<condition>/
  manifest.csv
  <speaker>_<condition>_R001.wav
  ...
```

## Privacy rule

**Never commit recordings.** `data/recordings/` and `*.wav` / `*.m4a` are git-ignored so personal audio is never pushed to git or DVC.
