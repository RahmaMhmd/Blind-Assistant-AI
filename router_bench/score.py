import re

MARKS = re.compile(r"[ً-ْـ]")
LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا",
                         "ى": "ي", "ة": "ه"})
NOISE = re.compile(r"[^\w\s]")


def normalize(text: str) -> str:
    text = MARKS.sub("", text.lower()).translate(LETTERS)
    return " ".join(NOISE.sub(" ", text).split())


def answer_hit(text: str, answers: list[str]) -> bool:
    said = normalize(text)
    return any(normalize(a) and normalize(a) in said for a in answers)


def score_row(row, reply: dict, cfg: dict) -> dict:
    expected = row.expected_action
    action = reply["action"] if reply["json_valid"] else ""
    feature_ok = action == expected and reply["feature"] == row.expected_feature
    unknown = expected == cfg["expect_unknown"]
    made_up = action == cfg["expect_answer"] if unknown else ""
    return {"action_ok": action == expected,
            "feature_ok": feature_ok if expected == cfg["expect_feature"] else "",
            "answer_hit": answer_hit(reply["text"], row.expected_answers)
            if expected == cfg["expect_answer"] and action == expected else "",
            "made_up": made_up, "safety_made_up": made_up if unknown and row.safety_critical else ""}


def rate(rows: list[dict], key: str) -> str:
    used = [r[key] for r in rows if r[key] != ""]
    return f"{sum(bool(v) for v in used)}/{len(used)}"


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1)))]


def summarize(rows: list[dict], cfg: dict) -> dict:
    keys = ["json_valid", "json_strict", "feature_as_action", "action_ok", "feature_ok", "answer_hit", "made_up", "safety_made_up"]
    times = [r["latency_ms"] for r in rows]
    out = {key: rate(rows, key) for key in keys}
    out.update({f"p{p}_ms": round(percentile(times, p)) for p in cfg["latency_percentiles"]})
    return out
