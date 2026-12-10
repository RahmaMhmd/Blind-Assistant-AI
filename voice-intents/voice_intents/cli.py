import argparse
from pathlib import Path

from .apply_review import apply_review_decisions
from .checks import run_checks
from .files import settings
from .phone_eval import run_phone_evaluation
from .phone_r2 import export_trimmed_wavs, run_phone_r2_report
from .recorder import run_recording
from .script_tools import write_review_sheet, write_script_files
from .val_r3 import run_validation_r3
from .validate_run import run_validation
from .workflows import run_manifest, run_smoke, train_and_export


def absolute(value):
    return str(Path(value).resolve()) if value else None


def build_parser():
    cfg = settings()
    paths = cfg["paths"]
    parser = argparse.ArgumentParser(prog="voice_intents")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    sub.add_parser("script")
    sub.add_parser("review")
    train = sub.add_parser("train")
    train.add_argument("--final", action="store_true")
    smoke = sub.add_parser("smoke")
    smoke.add_argument("--csv", default=paths["smoke_csv"])
    smoke.add_argument("--labels", default=paths["smoke_labels"])
    smoke.add_argument("--model", default=paths["model"])
    manifest = sub.add_parser("manifest")
    manifest.add_argument("--manifest", required=True)
    manifest.add_argument("--transcripts")
    manifest.add_argument("--model", default=paths["model"])
    record = sub.add_parser("record")
    record.add_argument("--speaker", required=True)
    record.add_argument("--condition", required=True)
    record.add_argument("--device", default=cfg["recording"]["default_device"])
    sub.add_parser("validate")
    sub.add_parser("phone-report")
    sub.add_parser("export-trimmed")
    sub.add_parser("phone-r2-report")
    sub.add_parser("apply-review")
    sub.add_parser("validate-r3")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "check":
        errors, total, train, test = run_checks()
        print(f"pool={total} train={train} test={test} errors={len(errors)}")
        print("\n".join(errors))
        return 1 if errors else 0
    if args.command == "script":
        print(f"wrote {write_script_files()} script rows")
    elif args.command == "review":
        print(f"wrote {write_review_sheet()} review rows")
    elif args.command == "train":
        print(train_and_export(args.final))
    elif args.command == "smoke":
        run_smoke(absolute(args.model), absolute(args.csv), absolute(args.labels))
        print("wrote smoke report")
    elif args.command == "manifest":
        run_manifest(absolute(args.model), absolute(args.manifest), absolute(args.transcripts))
        print("wrote manifest report")
    elif args.command == "record":
        run_recording(args.speaker, args.condition, args.device)
    elif args.command == "validate":
        n, models = run_validation()
        print(f"validated {n} clips across {models}")
    elif args.command == "phone-report":
        print(f"wrote phone report for {run_phone_evaluation()}")
    elif args.command == "export-trimmed":
        n, out = export_trimmed_wavs()
        print(f"exported {n} trimmed wavs to {out}")
    elif args.command == "phone-r2-report":
        print(f"wrote phone_S01_r2.md diffs={run_phone_r2_report()}")
    elif args.command == "apply-review":
        counts, total = apply_review_decisions()
        print(f"applied {total} review rows: {counts}")
    elif args.command == "validate-r3":
        reverted, digest = run_validation_r3()
        print(f"reverted={reverted} sha256={digest}")
    return 0
