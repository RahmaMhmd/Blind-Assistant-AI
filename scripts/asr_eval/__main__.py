import argparse
import json
import sys
from datetime import date
from pathlib import Path

from src.evaluation.config import REPO_ROOT, load_config
from src.evaluation.normalization import get_normalizer
from src.evaluation.registry import build_adapter
from src.evaluation.testset import load_evalset
from src.service.speech.postprocess import load_post_processor

from .cardinfo import build_card
from .emit import claimed_for, percentiles, write_not_run, write_run
from .loop import OK, transcribe_all
from .score import clip_counts, paired_wer_difference, score

TIME_BOX_MINUTES = 90
ESTIMATE_CLIPS = 5
NOT_RUN_EXIT = 2


def speakers(testset: str, root: Path | None) -> dict:
    base = root or REPO_ROOT / load_config()["paths"]["testsets_dir"]
    manifest = json.loads((base / testset / "manifest.json").read_text(encoding="utf-8"))
    return {item["id"]: item.get("speaker") or item["id"] for item in manifest["samples"]}


def main(argv=None, build=build_adapter, root: Path | None = None) -> int:
    args = _parser().parse_args(argv)
    evalset = load_evalset(args.testset, root)
    adapter = build(args.model)
    device = getattr(adapter, "device", "see config")
    outcome = transcribe_all(adapter, evalset.samples, args.time_box_minutes, args.estimate_clips)
    folder = Path(args.out) / f"{date.today().isoformat()}_{args.model}_{args.testset}"
    rows = outcome.rows
    groups_by_id = speakers(args.testset, root)
    groups = [groups_by_id[r["id"]] for r in rows]
    card = build_card(args.model, args.testset, args.condition, len(rows), len(set(groups)), str(device))

    if outcome.status != OK:
        write_not_run(folder, card, f"{outcome.status}: {outcome.reason}")
        return NOT_RUN_EXIT

    normalize = get_normalizer()
    off = [clip_counts(r["reference"], r["hypothesis"], normalize) for r in rows]
    metrics = score(off, groups)
    if args.lexicon:
        post = load_post_processor(args.lexicon, normalize)
        on = [clip_counts(r["reference"], post(r["hypothesis"]), normalize) for r in rows]
        metrics["wer_postprocess_on"] = score(on, groups)["wer"]
        metrics["wer_postprocess_delta"] = paired_wer_difference(off, on, groups)
    metrics["latency_model_s"] = {"value": None, "detail": percentiles([r["model_s"] for r in rows])}
    metrics["latency_wall_s"] = {"value": None, "detail": percentiles([r["wall_s"] for r in rows])}
    clip_wer = [c["w_err"] / c["w_len"] for c in off]
    result = {"card": card, "status": OK, "claimed": claimed_for(args.model), "metrics": metrics}
    write_run(folder, result, rows, clip_wer, args.condition)
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m scripts.asr_eval")
    parser.add_argument("--model", required=True)
    parser.add_argument("--testset", required=True)
    parser.add_argument("--condition", default="unspecified")
    parser.add_argument("--time-box-minutes", type=float, default=TIME_BOX_MINUTES)
    parser.add_argument("--estimate-clips", type=int, default=ESTIMATE_CLIPS)
    parser.add_argument("--lexicon", default=None)
    parser.add_argument("--out", default="reports")
    return parser


if __name__ == "__main__":
    sys.exit(main())
