import argparse
from pathlib import Path
import sys

from .importer import import_result_file
from .registry import build_adapter
from .report import format_rows, format_summary, row_records, summarize, summarize_slices, write_report_bundle
from .runner import run
from .testset import load_evalset
from .tracking import log_evaluation


def _run_eval(args: argparse.Namespace) -> int:
    evalset = load_evalset(args.testset)
    adapter = build_adapter(args.model)
    result = run(adapter, evalset)
    summary = summarize(result)
    slices = summarize_slices(result, args.slice_by) if args.slice_by else None

    print(format_summary(summary))
    if slices:
        print("\n--- slices ---")
        for slice_key, slice_sum in slices.items():
            print(f"[{args.slice_by}={slice_key}] samples={slice_sum['samples']} ci={slice_sum.get('ci')}")
    if args.details:
        print("\n" + format_rows(result))
    if not args.no_report:
        out_dir = Path(args.output_dir) if args.output_dir else None
        bundle_dir = write_report_bundle(result, summary, slices=slices, out_dir=out_dir, condition=args.condition)
        print(f"\nsaved report bundle: {bundle_dir}")
    if args.track:
        run_id = log_evaluation(summary, row_records(result))
        print(f"saved in MLflow, run id: {run_id}")
    return 0


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    try:
        if raw_argv and raw_argv[0] == "import-result":
            imp = argparse.ArgumentParser(prog="python -m src.evaluation import-result")
            imp.add_argument("json_path")
            imp.add_argument("--slice-by", default=None)
            imp.add_argument("--output-dir", default=None)
            imp.add_argument("--track", action="store_true")
            imp.add_argument("--no-report", action="store_true")
            return import_result_file(imp.parse_args(raw_argv[1:]))

        parser = argparse.ArgumentParser(prog="python -m src.evaluation", description="Measure one model on one test set.")
        parser.add_argument("--model", required=True)
        parser.add_argument("--testset", required=True)
        parser.add_argument("--slice-by", default=None)
        parser.add_argument("--output-dir", default=None)
        parser.add_argument("--condition", default="default (local CPU, offline)")
        parser.add_argument("--no-report", action="store_true")
        parser.add_argument("--details", action="store_true")
        parser.add_argument("--track", action="store_true")
        return _run_eval(parser.parse_args(raw_argv))
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
