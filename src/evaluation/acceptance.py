from pathlib import Path

import yaml

from .config import REPO_ROOT

ACCEPTANCE_PATH = REPO_ROOT / "configs" / "acceptance.yaml"

PASS = "PASS"
FAIL = "FAIL"
NOT_EVALUATED = "NOT_EVALUATED"


def load_acceptance(path: Path | None = None) -> dict:
    target = path or ACCEPTANCE_PATH
    if not target.is_file():
        return {"features": {}}
    with target.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {"features": {}}


def _check_gate(value: float, direction: str, threshold: float) -> bool:
    if direction == "lte":
        return value <= threshold
    if direction == "gte":
        return value >= threshold
    raise ValueError(f"unknown gate direction: {direction}")


def evaluate_acceptance(
    summary: dict,
    feature: str | None = None,
    acceptance_cfg: dict | None = None,
) -> str:
    """Return PASS, FAIL, or NOT_EVALUATED. Never returns PASS without a 95% CI."""
    cfg = acceptance_cfg if acceptance_cfg is not None else load_acceptance()
    features = cfg.get("features", {})
    key = feature or summary.get("task", "")
    if key not in features:
        return NOT_EVALUATED
    gate = features[key]
    metric = gate["metric"]
    if metric not in summary or summary.get("samples", 0) == 0:
        return NOT_EVALUATED

    ci = summary.get("ci") or {}
    if metric not in ci or len(ci[metric]) != 2:
        return FAIL

    ok = _check_gate(float(summary[metric]), gate["direction"], float(gate["threshold"]))
    sec_metric = gate.get("secondary_metric")
    if ok and sec_metric:
        if sec_metric not in summary or sec_metric not in ci:
            return FAIL
        ok = _check_gate(
            float(summary[sec_metric]),
            gate["secondary_direction"],
            float(gate["secondary_threshold"]),
        )
    return PASS if ok else FAIL
