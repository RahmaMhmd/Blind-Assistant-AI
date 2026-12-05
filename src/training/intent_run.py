import argparse
import json
import sys
from pathlib import Path

from src.contracts import SupportedLanguage
from src.evaluation.normalization import get_normalizer
from src.service.speech.command_list import load_command_list
from src.service.speech.factory import build_intent_service
from src.service.speech.intent_rules import load_rule_engine
from src.service.speech.settings import SpeechSettings

from .intent_cv import cross_validate
from .intent_final import run_final
from .intent_finetune import DA_MODEL, MIX_MODEL, camelbert_factory, finetune, logits_function
from .intent_package import calibrate_and_write
from .intent_rows import load_rows
from .intent_select import score, select

LANGUAGE = SupportedLanguage.EGYPTIAN_ARABIC.value
SELECTION_FILE = Path("phase3/b/selection.json")
RULES_COMPLEXITY = 1
MODEL_COMPLEXITY = 2


def _rows(commands, path):
    required = {name: commands.required_slot(name) for name in commands.labels if commands.required_slot(name)}
    return load_rows(path, commands.labels, required)


def do_select(args) -> int:
    commands = load_command_list(args.commands)
    rows, labels = _rows(commands, args.train), commands.labels
    candidates = []
    if args.rules:
        engine = load_rule_engine(args.rules, get_normalizer())
        rule_factory = lambda train: lambda text: (engine.classify(text, LANGUAGE).intent, None)
        candidates.append(("rules", RULES_COMPLEXITY, rule_factory))
    if args.camelbert:
        for name, model_id in (("camelbert-da", DA_MODEL), ("camelbert-mix", MIX_MODEL)):
            candidates.append((name, MODEL_COMPLEXITY, camelbert_factory(labels, model_id)))
    scored = [score(name, size, cross_validate(rows, factory), labels) for name, size, factory in candidates]
    chosen = select(scored)
    SELECTION_FILE.parent.mkdir(parents=True, exist_ok=True)
    SELECTION_FILE.write_text(json.dumps({"scored": [c.__dict__ for c in scored],
                                          "chosen": chosen.name if chosen else None}), encoding="utf-8")
    print(chosen.name if chosen else "NO CANDIDATE MET THE FALSE ACCEPT CAP")
    return 0


def do_package(args) -> int:
    commands = load_command_list(args.commands)
    train, dev = _rows(commands, args.train), _rows(commands, args.dev)
    if {r.group for r in train} & {r.group for r in dev}:
        raise ValueError("a writer appears in both train and dev")
    model, tokenizer, device = finetune(train, commands.labels, args.model_id)
    out = Path(args.out_dir)
    model.save_pretrained(out), tokenizer.save_pretrained(out)
    calibrate_and_write(logits_function(model, tokenizer, device), commands.labels, dev, out, args.name, args.version)
    return 0


def do_final(args) -> int:
    commands = load_command_list(args.commands)
    service = build_intent_service(SpeechSettings(
        command_list_path=args.commands, intent_backend=args.backend, intent_rules_path=args.rules,
        slot_rules_path=args.slots, intent_model_dir=args.model_dir))
    def predict(text):
        result = service.classify(text, LANGUAGE)
        return result.intent, result.confidence
    run_final(predict, service.slots.extract, _rows(commands, args.test), commands.labels, args.model,
              args.testset, Path(args.lock), args.condition, args.out)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.training.intent_run")
    sub = parser.add_subparsers(dest="cmd", required=True)
    pick = sub.add_parser("select")
    pick.add_argument("--commands", required=True)
    pick.add_argument("--train", required=True)
    pick.add_argument("--rules")
    pick.add_argument("--camelbert", action="store_true")
    pack = sub.add_parser("package")
    for flag in ("commands", "train", "dev", "out-dir", "name", "version"):
        pack.add_argument(f"--{flag}", required=True)
    pack.add_argument("--model-id", default=DA_MODEL)
    last = sub.add_parser("final")
    for flag in ("commands", "test", "lock", "model", "testset", "condition"):
        last.add_argument(f"--{flag}", required=True)
    last.add_argument("--backend", default="rules")
    for flag in ("rules", "slots", "model-dir"):
        last.add_argument(f"--{flag}")
    last.add_argument("--out", default="reports")
    args = parser.parse_args(argv)
    return {"select": do_select, "package": do_package, "final": do_final}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
