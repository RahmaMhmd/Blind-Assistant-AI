from . import constants as c


def summary_line(name, summary):
    total = summary["total"]
    return (f"| {name} | {total} | {summary[c.CORRECT]} | {summary[c.ASK_CONFIRM]} | {summary[c.REPEAT]} | {summary[c.WRONG]} "
            f"| {summary['argmax_correct']} |")


def summary_table(groups):
    head = "| group | n | accepted correct | ask_confirm | asked to repeat | accepted wrong | argmax correct |\n|---|---|---|---|---|---|---|\n"
    return head + "\n".join(summary_line(name, summary) for name, summary in groups.items()) + "\n"


def verdict(row):
    if row["outcome"] == c.CORRECT:
        return "recovered"
    if row["outcome"] == c.WRONG:
        return "WRONG ACCEPT"
    if row["outcome"] == c.ASK_CONFIRM:
        return "ask_confirm right" if row["argmax_ok"] else "ask_confirm wrong"
    return "rejected, argmax right" if row["argmax_ok"] else "rejected, argmax wrong"


def clip_table(rows):
    head = "| # | expected | ASR text | normalized | top1 | score | runner-up | margin | decision | verdict |\n"
    head += "|---|---|---|---|---|---|---|---|---|---|\n"
    lines = []
    for number, row in enumerate(rows, 1):
        d = row["decision"]
        decision = d.status + (f" ({d.reason})" if d.reason else "")
        lines.append(f"| {number} | {row['expected']} | {row['raw']} | {d.text} | {d.intent} | {d.score:.2f} "
                     f"| {d.runner_up} | {d.margin:.2f} | {decision} | {verdict(row)} |")
    return head + "\n".join(lines) + "\n"


def confusion_lines(pairs):
    return "\n".join(f"- {expected} -> {predicted}: {count}" for (expected, predicted), count in pairs) or "- none"
