from collections import Counter, defaultdict

from . import constants as c


def outcome(decision, expected):
    if decision.status == c.REPEAT:
        return c.REPEAT
    if decision.status == c.ASK_CONFIRM:
        return c.ASK_CONFIRM
    return c.CORRECT if decision.intent == expected else c.WRONG


def run_rows(engine, items):
    rows = []
    for item in items:
        decision = engine.decide(item["raw"])
        rows.append({**item, "decision": decision, "outcome": outcome(decision, item["expected"]),
                     "argmax_ok": decision.intent == item["expected"]})
    return rows


def summarize(rows):
    counts = Counter(row["outcome"] for row in rows)
    return {
        "total": len(rows),
        c.CORRECT: counts[c.CORRECT],
        c.WRONG: counts[c.WRONG],
        c.REPEAT: counts[c.REPEAT],
        c.ASK_CONFIRM: counts[c.ASK_CONFIRM],
        "argmax_correct": sum(row["argmax_ok"] for row in rows),
    }


def group_summary(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row.get(key) or "(blank)"].append(row)
    return {name: summarize(items) for name, items in sorted(groups.items())}


def confusions(rows, limit):
    pairs = Counter((row["expected"], row["decision"].intent) for row in rows if not row["argmax_ok"])
    return pairs.most_common(limit)
