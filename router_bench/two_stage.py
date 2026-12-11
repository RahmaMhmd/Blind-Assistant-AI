import json

from .settings import HERE


def prompt(cfg: dict, name: str, features: dict) -> str:
    lines = "\n".join(f"- {k}: {v}" for k, v in features.items())
    text = (HERE / cfg["two_stage"][name]).read_text(encoding="utf-8")
    return text.replace("<<FEATURES>>", lines).replace("<<LANGUAGE>>", cfg["answer_language"])


def route_schema(cfg: dict, features: list[str]) -> dict:
    moves = features + [cfg["two_stage"]["photo_move"], cfg["two_stage"]["outside_move"]]
    return {"type": "object", "properties": {"action": {"enum": moves}}, "required": ["action"],
            "additionalProperties": False}


def answer_schema(cfg: dict) -> dict:
    props = {"action": {"enum": [cfg["expect_answer"], cfg["expect_unknown"]]}, "text": {"type": "string"},
             "reason": {"enum": cfg["two_stage"]["answer_reasons"]}}
    return {"type": "object", "properties": props, "required": ["action"], "additionalProperties": False}


def result(action: str, feature: str = "", text: str = "", reason: str = "") -> dict:
    return {"json_valid": True, "json_strict": True, "feature_as_action": False,
            "action": action, "feature": feature, "text": text, "reason": reason}


def decide(row, cfg: dict, features: dict, call) -> tuple[str, float, int, dict]:
    ts = cfg["two_stage"]
    raw, ms, tokens = call(prompt(cfg, "route_prompt", features), route_schema(cfg, list(features)), True)
    move = json.loads(raw).get("action", "")
    if move in features:
        return raw, ms, tokens, result(cfg["expect_feature"], move)
    if move != ts["photo_move"]:
        return raw, ms, tokens, result(cfg["expect_unknown"], reason=ts["reason_outside"])
    if row.image is None:
        return raw, ms, tokens, result(cfg["expect_unknown"], reason=ts["reason_no_image"])
    raw2, ms2, tokens2 = call(prompt(cfg, "answer_prompt", features), answer_schema(cfg), True)
    reply = json.loads(raw2)
    if reply.get("action") == cfg["expect_answer"] and str(reply.get("text", "")).strip():
        return raw + " | " + raw2, ms + ms2, tokens + tokens2, result(cfg["expect_answer"], text=reply["text"].strip())
    reason = reply.get("reason") or ts["reason_not_sure"]
    return raw + " | " + raw2, ms + ms2, tokens + tokens2, result(cfg["expect_unknown"], reason=reason)
