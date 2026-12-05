import json
from pathlib import Path

from tools.benchmark_summary import build_summary_markdown, load_reports, main


def test_benchmark_summary_merges_multiple_reports(tmp_path: Path):
    r1 = tmp_path / "phone_a.json"
    r2 = tmp_path / "phone_b.json"
    r1.write_text(
        json.dumps(
            {
                "deviceBefore": {"model": "Phone A", "sdkInt": 35, "batteryPct": 88, "isCharging": False, "tempC": 32.0},
                "deviceAfter": {"tempC": 34.0},
                "results": [
                    {
                        "name": "dfine_small_int8",
                        "delegate": "cpu",
                        "status": "ok",
                        "medianMs": 1400.0,
                        "repeatMedianMs": 1410.0,
                        "repeatSpreadMs": 25.0,
                        "p95Ms": 1600.0,
                        "memDeltaMb": 66.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    r2.write_text(
        json.dumps(
            {
                "deviceBefore": {"model": "Phone B", "sdkInt": 33, "batteryPct": 72, "isCharging": True, "tempC": 30.0},
                "deviceAfter": {"tempC": 33.5},
                "results": [
                    {"name": "paddleocr_arabic_rec", "delegate": "nnapi", "status": "ok", "medianMs": 92.5, "p95Ms": 110.0, "memDeltaMb": 12.0}
                ],
                "sustainedTrace": [
                    {"elapsedSec": 10, "tempC": 31.0, "batteryPct": 72, "p50Ms": 90.0, "p95Ms": 105.0},
                    {"elapsedSec": 300, "tempC": 36.5, "batteryPct": 68, "p50Ms": 108.0, "p95Ms": 125.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    out_md = tmp_path / "summary.md"
    assert main([str(r1), str(r2), "--out", str(out_md)]) == 0
    text = out_md.read_text(encoding="utf-8")
    assert "Phone A" in text and "Phone B" in text
    assert "1410.00" in text and "25.00" in text
    assert "sustained_trace" in text
    assert len(load_reports([r1, r2])) == 2
    assert "paddleocr_arabic_rec" in build_summary_markdown(load_reports([r1, r2]))
