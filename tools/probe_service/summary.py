import statistics

FIELDS = ("phone", "intent", "condition", "file", "heard", "intent_got", "asr_ms", "intent_ms", "total_ms",
          "status", "error")


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))]


def summarize(rows: list[dict]) -> dict:
    times = [float(r["total_ms"]) for r in rows if r["status"] == "ok"]
    failed = len(rows) - len(times)
    if not times:
        return {"count": len(rows), "failed": failed}
    return {"count": len(rows), "failed": failed, "median_ms": round(statistics.median(times)),
            "p95_ms": round(percentile(times, 0.95)), "max_ms": round(max(times))}
