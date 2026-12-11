import json
import sys
import types

from router_bench.inputs import HERE
from router_bench.settings import load_settings

CFG = load_settings()


class Chat:
    def __init__(self, seen):
        self.seen = seen

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def send_message(self, contents):
        self.seen.append(contents)
        return {"content": [{"text": json.dumps({"action": "answer", "text": "x"})}]}


class Engine(Chat):
    def __init__(self, path, **kwargs):
        super().__init__([])

    def create_conversation(self, **kwargs):
        return Chat(self.seen)


def fake_litert():
    lt = types.ModuleType("litert_lm")
    lt.Backend = types.SimpleNamespace(CPU=lambda: "cpu")
    lt.Engine, lt.Message = Engine, types.SimpleNamespace(system=lambda s: s)
    lt.ThinkingConfig = lambda **k: k
    lt.Content = types.SimpleNamespace(ImageFile=lambda absolute_path: absolute_path)
    lt.Contents = types.SimpleNamespace(of=lambda *parts: parts)
    return lt


def test_run_cpu_blocks_answers_without_photo(tmp_path, monkeypatch):
    model = tmp_path / "m.litertlm"
    model.write_bytes(b"0")
    monkeypatch.setitem(sys.modules, "litert_lm", fake_litert())
    monkeypatch.setattr("router_bench.cpu.fetch", lambda cfg, key: model)
    from router_bench.cpu import run_cpu

    summary = run_cpu("cpu-test", "e4b", HERE / CFG["smoke_csv"], tmp_path)
    rows = (tmp_path / "cpu-test" / "results.csv").read_text(encoding="utf-8-sig")
    assert summary["rows"] == 10 and summary["made_up"].startswith("0/")
    assert ",answer," not in rows.split("\n", 1)[1]
