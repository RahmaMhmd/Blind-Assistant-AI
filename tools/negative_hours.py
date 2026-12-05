import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from tools.audio_io import duration_seconds
from tools.phase3_common import load_audio_config

SECONDS_PER_HOUR = 3600


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    folder = Path(parser.parse_args().folder)
    seconds = [duration_seconds(path) for path in sorted(folder.rglob("*.wav"))]
    summary = {
        "folder": str(folder),
        "files": len(seconds),
        "seconds": round(sum(seconds), 3),
        "hours": round(sum(seconds) / SECONDS_PER_HOUR, 4),
        "computed_at": datetime.now(timezone.utc).isoformat(),
    }
    target = Path(load_audio_config()["negative"]["summary"])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
