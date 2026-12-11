import json
import re

BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def load_json(text: str) -> tuple[dict | None, bool]:
    try:
        return json.loads(text.strip()), True
    except json.JSONDecodeError:
        pass
    match = BLOCK.search(text)
    if not match:
        return None, False
    try:
        return json.loads(match.group(0)), False
    except json.JSONDecodeError:
        return None, False


def flatten(obj, features: list[str], cfg: dict):
    if cfg.get("reply_style") == "flat" and isinstance(obj, dict) and obj.get("action") in features:
        return {**obj, "action": cfg["expect_feature"], "feature": obj["action"]}
    return obj


def check_reply(obj, actions: list[str], features: list[str], cfg: dict) -> dict:
    obj = flatten(obj, features, cfg)
    out = {"json_valid": False, "action": "", "feature": "", "text": ""}
    if not isinstance(obj, dict) or obj.get("action") not in actions:
        return out
    action = obj["action"]
    feature = str(obj.get("feature") or "")
    text = str(obj.get("text") or "").strip()
    if action == cfg["expect_feature"] and feature not in features:
        return {**out, "action": action, "feature": feature}
    if action == cfg["expect_answer"] and not text:
        return {**out, "action": action}
    return {"json_valid": True, "action": action, "feature": feature, "text": text}


def read_reply(raw: str, actions: list[str], features: list[str], cfg: dict) -> dict:
    obj, strict = load_json(raw)
    named = isinstance(obj, dict) and obj.get("action") in features
    return {**check_reply(obj, actions, features, cfg), "json_strict": strict, "feature_as_action": named}
