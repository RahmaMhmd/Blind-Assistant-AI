import argparse
import json
from pathlib import Path
import shutil
import subprocess

import yaml

DEFAULT_CONFIG = Path("configs/benchmark_push.yaml")
SHERPA_KEYS = ("encoderFile", "decoderFile", "joinerFile", "tokensFile", "keywordsFile")


def collect_expected_files(bench_cfg: dict) -> list[str]:
    names: list[str] = []
    for section in ("onnxModels", "tfliteModels", "kwsModels"):
        names.extend(item["file"] for item in bench_cfg.get(section, []) if item.get("file"))
    for item in bench_cfg.get("sherpaKwsModels", []):
        names.extend(item[k] for k in SHERPA_KEYS if item.get(k))
    if bench_cfg.get("vad", {}).get("file"):
        names.append(bench_cfg["vad"]["file"])
    return list(dict.fromkeys(names))


def resolve_entries(cfg: dict, root: Path) -> list[dict]:
    bench_cfg = json.loads((root / cfg["benchmark_config"]).read_text(encoding="utf-8"))
    sources = cfg.get("sources", {})
    return [
        {"file": n, "local_path": root / s["local_path"] if s.get("local_path") else None, "dvc_target": s.get("dvc_target")}
        for n in collect_expected_files(bench_cfg)
        for s in [sources.get(n, {})]
    ]


def check_one_adb_device(adb_bin: str) -> str:
    exe = shutil.which(adb_bin) or adb_bin
    if not shutil.which(exe):
        raise RuntimeError(f"adb not found ({adb_bin}); install Android platform-tools first")
    out = subprocess.check_output([exe, "devices"], text=True)
    lines = [line.strip().split() for line in out.splitlines()[1:] if line.strip()]
    ready = [parts[0] for parts in lines if len(parts) >= 2 and parts[1] == "device"]
    if len(ready) != 1:
        raise RuntimeError(f"expected exactly 1 connected adb device, found {len(ready)}: {lines}")
    return ready[0]


def pull_targets(entries: list[dict], dvc_bin: str, root: Path, skip_missing: bool) -> None:
    exe = str(root / dvc_bin) if (root / dvc_bin).is_file() else (shutil.which("dvc") or dvc_bin)
    targets = list(dict.fromkeys(e["dvc_target"] for e in entries if e["dvc_target"] and not (e["local_path"] and e["local_path"].is_file())))
    for target in targets:
        if subprocess.run([exe, "pull", "-j", "4", target], cwd=root, check=False).returncode != 0 and not skip_missing:
            raise RuntimeError(f"dvc pull failed for {target} (use --skip-missing to continue)")


def format_table(entries: list[dict]) -> str:
    rows = ["file | dvc_target | status | size_mb", "--- | --- | --- | ---"]
    for e in entries:
        exists = bool(e["local_path"] and e["local_path"].is_file())
        size = f"{e['local_path'].stat().st_size / (1024 * 1024):.2f}" if exists else "not verified"
        status = "present" if exists else ("missing" if e["dvc_target"] else "no_source")
        rows.append(f"{e['file']} | {e['dvc_target'] or 'none'} | {status} | {size}")
    return "\n".join(rows)


def push_models(config_path: Path, root: Path, list_only: bool = False, skip_missing: bool = False) -> int:
    cfg = yaml.safe_load((root / config_path).read_text(encoding="utf-8"))
    entries = resolve_entries(cfg, root)
    if list_only:
        print(format_table(entries))
        return 0
    check_one_adb_device(cfg["adb_bin"])
    pull_targets(entries, cfg["dvc_bin"], root, skip_missing)
    missing = [e["file"] for e in entries if not (e["local_path"] and e["local_path"].is_file())]
    if missing and not skip_missing:
        raise RuntimeError(f"missing model files ({len(missing)}): {', '.join(missing)} (use --skip-missing)")
    adb = shutil.which(cfg["adb_bin"]) or cfg["adb_bin"]
    dest = cfg["device_files_dir"].rstrip("/")
    subprocess.check_call([adb, "shell", "mkdir", "-p", dest])
    for e in entries:
        if e["local_path"] and e["local_path"].is_file():
            subprocess.check_call([adb, "push", str(e["local_path"]), f"{dest}/{e['file']}"])
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python tools/push_benchmark_models.py")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--list", action="store_true", dest="list_only")
    parser.add_argument("--skip-missing", action="store_true")
    args = parser.parse_args(argv)
    return push_models(Path(args.config), Path("."), list_only=args.list_only, skip_missing=args.skip_missing)


if __name__ == "__main__":
    raise SystemExit(main())
