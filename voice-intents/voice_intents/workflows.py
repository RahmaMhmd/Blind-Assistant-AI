from .bundle import load_context, model_parts
from .dataset import load_pool, split
from .engine import Engine
from .evaluate import confusions, group_summary, run_rows, summarize
from .scorer import Scorer
from .files import read_csv, read_json, settings, write_json, write_text
from .reports import clip_table, confusion_lines, summary_table
from .train import build_model, fit


def golden_entries(engine, raws):
    entries = []
    digits = settings()["export"]["score_decimals"]
    for raw in raws:
        decision = engine.decide(raw)
        scores = {name: round(value, digits) for name, value in engine.scorer.probabilities(decision.text).items()}
        entries.append({"raw": raw, "text": decision.text, "has_latin": engine.normalizer(raw).has_latin,
                        "status": decision.status, "reason": decision.reason, "intent": decision.intent,
                        "scores": scores if decision.text else {}})
    return entries


def parity_gap(vectorizer, classifier, model, test):
    scorer = Scorer(model)
    expected = classifier.predict_proba(vectorizer.transform([item.text for item in test]))
    names = list(classifier.classes_)
    return max(abs(scorer.probabilities(item.text)[name] - row[index])
               for item, row in zip(test, expected) for index, name in enumerate(names))


def train_and_export(final):
    cfg = settings()
    normalizer, slots, intents = load_context()
    pool = load_pool(intents, normalizer)
    train, test = split(pool, cfg["split"]["test_fraction"], cfg["split"]["seed"])
    parts = model_parts(normalizer, slots, intents)
    digits = cfg["export"]["weight_decimals"]
    vectorizer, classifier = fit(train, cfg["features"], cfg["model"])
    model = build_model(vectorizer, classifier, parts, digits)
    items = [{"raw": item.raw, "expected": item.intent} for item in test]
    rows = run_rows(Engine(model), items)
    gap = parity_gap(vectorizer, classifier, model, test)
    shipped = build_model(*fit(pool, cfg["features"], cfg["model"]), parts, digits) if final else model
    write_json(cfg["paths"]["model"], shipped)
    engine = Engine(shipped)
    cases = read_json(cfg["paths"]["normalizer_cases"])
    raws = [case["raw"] for case in cases] + [item.raw for item in test[: cfg["export"]["golden_test_items"]]]
    write_json(cfg["paths"]["golden"], {"cases": golden_entries(engine, raws)}, indent=1)
    groups = {"ALL held-out": summarize(rows)}
    groups.update(group_summary(rows, "expected"))
    report = [f"# Held-out report (synthetic phrasings, not real speech)\n",
              f"train={len(train)} test={len(test)} intents={len(model['intents'])} shipped_model={'all data' if final else 'train split'}\n",
              f"max |scorer - sklearn| on test = {gap:.6f}\n", summary_table(groups),
              "## Top confusions (argmax)\n", confusion_lines(confusions(rows, cfg["report_top_confusions"]))]
    write_text(f"{cfg['paths']['reports_dir']}/heldout.md", "\n".join(report) + "\n")
    return summarize(rows), gap, len(train), len(test)


def run_smoke(model_path, csv_path, labels_path):
    engine = Engine(read_json(model_path))
    labels = {row["timestamp"]: row for row in read_csv(labels_path)}
    items = [{"raw": row["text"], "expected": labels[row["timestamp"]]["expected_intent"],
              "stamp": row["timestamp"]} for row in read_csv(csv_path)]
    rows = sorted(run_rows(engine, items), key=lambda row: row["stamp"])
    text = "# Smoke test: 21 clips, one speaker. Not an accuracy figure.\n\n" + clip_table(rows)
    text += "\n" + summary_table({"ALL clips": summarize(rows)})
    write_text(f"{settings()['paths']['reports_dir']}/smoke.md", text)
    return rows


def run_manifest(model_path, manifest_path, transcripts_path):
    engine = Engine(read_json(model_path))
    normalizer, _, intents = load_context()
    known = {item.text for item in load_pool(intents, normalizer)}
    spoken = {row["id"]: row["text"] for row in read_csv(transcripts_path)} if transcripts_path else {}
    items = []
    for row in read_csv(manifest_path):
        raw = spoken.get(row["id"], row["expected_text"])
        items.append({**row, "raw": raw, "expected": row["expected_intent"],
                      "in_pool": str(normalizer(row["expected_text"]).text in known)})
    rows = run_rows(engine, items)
    mode = "ASR transcripts" if spoken else "expected_text (perfect ASR upper bound)"
    text = f"# Manifest evaluation, input = {mode}\n\n" + summary_table({"ALL": summarize(rows)})
    for key in ("condition", "device", "speaker_id", "in_pool"):
        text += f"\n## by {key}\n\n" + summary_table(group_summary(rows, key))
    write_text(f"{settings()['paths']['reports_dir']}/manifest.md", text)
    return rows
