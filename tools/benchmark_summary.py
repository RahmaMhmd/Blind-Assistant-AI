import argparse
import json
from pathlib import Path
import sys


def load_reports(paths: list[Path]) -> list[dict]:
    reports = []
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        data["_source_file"] = str(p)
        reports.append(data)
    return reports


def build_summary_markdown(reports: list[dict]) -> str:
    """Merge multiple Android device benchmark JSON reports into one markdown table."""
    lines = [
        "# On-Device Phone Benchmark Summary",
        "",
        "| Device | Android SDK | Run File | Battery | Charging | Temp Delta | Model | Delegate | Status | Median (ms) | Run Spread (ms) | P95 (ms) | RAM Delta (MB) | Accuracy |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for rep in reports:
        before = rep.get("deviceBefore", {})
        after = rep.get("deviceAfter", {})
        device = before.get("model", "unknown")
        sdk = before.get("sdkInt", "?")
        src_name = Path(rep.get("_source_file", "report.json")).name
        bat = f"{before.get('batteryPct', '?')}%"
        chg = str(before.get("isCharging", "unknown"))
        temp_d = f"{before.get('tempC', '?')} -> {after.get('tempC', '?')} C"
        for item in rep.get("results", []):
            delegate = item.get("delegate", "cpu")
            status = item.get("status", "unknown")
            med = item.get("repeatMedianMs", item.get("medianMs"))
            med_str = f"{med:.2f}" if isinstance(med, (int, float)) else "-"
            spread = item.get("repeatSpreadMs")
            spread_str = f"{spread:.2f}" if isinstance(spread, (int, float)) else "-"
            p95 = item.get("p95Ms")
            p95_str = f"{p95:.2f}" if isinstance(p95, (int, float)) else "-"
            ram = item.get("memDeltaMb")
            ram_str = f"{ram:.2f}" if isinstance(ram, (int, float)) else "-"
            acc = item.get("correctRate")
            acc_str = f"{acc * 100:.1f}%" if isinstance(acc, (int, float)) else "-"
            lines.append(
                f"| {device} | {sdk} | {src_name} | {bat} | {chg} | {temp_d} | `{item.get('name')}` | `{delegate}` | `{status}` | {med_str} | {spread_str} | {p95_str} | {ram_str} | {acc_str} |"
            )

        sus = rep.get("sustainedTrace") or []
        if sus:
            first, last = sus[0], sus[-1]
            lines.append(
                f"| {device} | {sdk} | {src_name} (sustained) | {last.get('batteryPct', '?')}% | {chg} | {first.get('tempC', '?')} -> {last.get('tempC', '?')} C | sustained_trace ({len(sus)} pts) | `cpu` | `ok` | {last.get('p50Ms', 0.0):.2f} | - | {last.get('p95Ms', 0.0):.2f} | - | - |"
            )

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python tools/benchmark_summary.py",
        description="Merge multiple Android benchmark JSON files into a markdown report.",
    )
    parser.add_argument("inputs", nargs="+", help="Paths or globs to benchmark JSON files")
    parser.add_argument("--out", default="reports/phone_benchmark_summary.md")
    args = parser.parse_args(argv)

    files: list[Path] = []
    for inp in args.inputs:
        p = Path(inp)
        if p.is_file():
            files.append(p)
        else:
            files.extend(sorted(Path(".").glob(inp)))
    if not files:
        print("error: no benchmark JSON files matched", file=sys.stderr)
        return 1

    md = build_summary_markdown(load_reports(files))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    print(f"wrote {out_path} from {len(files)} report(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
