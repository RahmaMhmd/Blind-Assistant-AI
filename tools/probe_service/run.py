import argparse
import sys

from tools.phase3_common import write_rows

from .cases import load_cases
from .client import ServiceClient
from .summary import FIELDS, summarize
from .synthetic import error_cases

OK = "ok"


def probe_one(client, case: dict, payload: bytes, language: str) -> dict:
    row = {name: case.get(name, "") for name in FIELDS}
    status, body, asr_ms = client.transcribe(payload, language)
    row.update(asr_ms=round(asr_ms), status=OK if status == 200 else f"http_{status}")
    if status != 200:
        row.update(error=str(body.get("error") or body.get("code") or body), total_ms=round(asr_ms))
        return row
    heard = body["transcript"]
    status, reply, intent_ms = client.classify(heard, language) if heard.strip() else (0, {}, 0.0)
    row.update(heard=heard, intent_ms=round(intent_ms), total_ms=round(asr_ms + intent_ms))
    row["intent_got"] = reply.get("intent", "")
    return row


def progress(items, label: str):
    try:
        from tqdm.auto import tqdm

        return tqdm(items, desc=label, unit="clip")
    except ImportError:
        return items


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.probe_service.run")
    parser.add_argument("--url", required=True)
    parser.add_argument("--sheet")
    parser.add_argument("--audio-root")
    parser.add_argument("--phone", default="service")
    parser.add_argument("--language", default="ar")
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--errors", action="store_true")
    parser.add_argument("--intents", nargs="*")
    parser.add_argument("--out", default="reports/probe_service.csv")
    args = parser.parse_args(argv)
    client = ServiceClient(args.url, args.timeout)
    work = []
    if args.sheet:
        work += [(c, c["path"].read_bytes()) for c in load_cases(args.sheet, args.audio_root, args.intents)]
    if args.errors:
        work += [({"intent": name, "condition": "error_case"}, data) for name, data in error_cases().items()]
    rows = [probe_one(client, {**case, "phone": args.phone}, data, args.language)
            for case, data in progress(work, args.phone)]
    write_rows(args.out, FIELDS, rows)
    print(summarize(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
