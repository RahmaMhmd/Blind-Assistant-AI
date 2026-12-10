import copy
import random
from collections import defaultdict
from .engine import Engine
from .val_metrics import eval_clip, summarize_slice


def split_lines_by_intent(rows, excluded_kinds, train_fraction, seed):
    by_intent = defaultdict(list)
    seen = set()
    for row in rows:
        if row["kind"] in excluded_kinds or row["id"] in seen:
            continue
        seen.add(row["id"])
        by_intent[row["expected_intent"]].append(row["id"])
    rng = random.Random(seed)
    tune_ids, eval_ids = set(), set()
    for intent in sorted(by_intent):
        ids = sorted(by_intent[intent])
        rng.shuffle(ids)
        cut = max(1, int(len(ids) * train_fraction)) if len(ids) > 1 else len(ids)
        tune_ids.update(ids[:cut])
        eval_ids.update(ids[cut:])
    return tune_ids, eval_ids


def apply_thresholds(model, overrides):
    patched = copy.deepcopy(model)
    for item in patched["intents"]:
        if item["id"] in overrides:
            item["min_score"] = overrides[item["id"]]["min_score"]
            item["min_margin"] = overrides[item["id"]]["min_margin"]
    return patched


def evaluate_with_model(model, rows):
    engine = Engine(model)
    return [{**row, **eval_clip(engine, row, row["asr_text"])} for row in rows]


def tune_thresholds(model, rows, vcfg):
    tcfg = vcfg["tuning"]
    excluded = set(vcfg["kinds"]["tune_excluded"])
    cmd_kinds = set(vcfg["kinds"]["command"])
    clean_rows = [r for r in rows if r["source"] == "clean"]
    tune_ids, eval_ids = split_lines_by_intent(clean_rows, excluded, tcfg["train_fraction"], tcfg["seed"])
    tune_rows = [r for r in clean_rows if r["id"] in tune_ids]
    eval_rows = [r for r in clean_rows if r["id"] in eval_ids]
    base_map = {item["id"]: (item["min_score"], item["min_margin"]) for item in model["intents"]}
    best_pair, best_key = None, None
    for sc in tcfg["score_grid"]:
        for mg in tcfg["margin_grid"]:
            overrides = {iid: {"min_score": sc, "min_margin": mg} for iid in base_map}
            scored = evaluate_with_model(apply_thresholds(model, overrides), tune_rows)
            cmd = [r for r in scored if r["kind"] in cmd_kinds]
            fil = [r for r in scored if r["kind"] not in cmd_kinds]
            wrong_r = sum(r["wrong_executed"] for r in cmd) / max(len(cmd), 1)
            fa_r = sum(r["false_accept"] for r in fil) / max(len(fil), 1)
            acc = sum(r["accepted_correct"] for r in cmd)
            key = (wrong_r <= tcfg["max_wrong_rate"], -wrong_r, -fa_r, acc)
            if best_key is None or key > best_key:
                best_key, best_pair = key, (sc, mg)
    proposed = {
        "note": "proposed thresholds tuned on S01 clean half split only never on near_command or broadcast",
        "seed": tcfg["seed"],
        "tune_line_count": len(tune_ids),
        "eval_line_count": len(eval_ids),
        "global_min_score": best_pair[0],
        "global_min_margin": best_pair[1],
        "intents": {iid: {"min_score": best_pair[0], "min_margin": best_pair[1]} for iid in sorted(base_map)},
    }
    tuned_model = apply_thresholds(model, proposed["intents"])
    base_eval = evaluate_with_model(model, eval_rows)
    tuned_eval = evaluate_with_model(tuned_model, eval_rows)
    held_nc = [r for r in clean_rows if r["kind"] in excluded]
    held_bc = [r for r in rows if r["source"] == "broadcast"]
    base_nc, tuned_nc = evaluate_with_model(model, held_nc), evaluate_with_model(tuned_model, held_nc)
    base_bc, tuned_bc = evaluate_with_model(model, held_bc), evaluate_with_model(tuned_model, held_bc)
    return {
        "proposed": proposed,
        "base_eval_cmd": summarize_slice([r for r in base_eval if r["kind"] in cmd_kinds]),
        "tuned_eval_cmd": summarize_slice([r for r in tuned_eval if r["kind"] in cmd_kinds]),
        "base_eval_filler": summarize_slice([r for r in base_eval if r["kind"] not in cmd_kinds]),
        "tuned_eval_filler": summarize_slice([r for r in tuned_eval if r["kind"] not in cmd_kinds]),
        "base_near_cmd": summarize_slice(base_nc), "tuned_near_cmd": summarize_slice(tuned_nc),
        "base_broadcast": summarize_slice(base_bc), "tuned_broadcast": summarize_slice(tuned_bc),
    }
