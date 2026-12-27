import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from router_bench.remote import body, run_remote, schema
from router_bench.serve import command
from router_bench.settings import load_features, load_settings

CFG = load_settings()
SEEN = []


class Fake(BaseHTTPRequestHandler):
    def do_POST(self):
        SEEN.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        text = json.dumps({"action": "unknown"})
        out = json.dumps({"choices": [{"message": {"content": text}}], "usage": {"completion_tokens": 4}})
        self.send_response(200)
        self.end_headers()
        self.wfile.write(out.encode())

    def log_message(self, *args):
        pass


def test_command_adds_quantization_only_when_set():
    assert "--quantization" in command(CFG, "int8") and "--quantization" not in command(CFG, "half")


def test_gemma_uses_bfloat16_and_qwen_uses_half():
    gemma, qwen = command(CFG, "gemma-e4b"), command(CFG, "half")
    assert gemma[gemma.index("--dtype") + 1] == "bfloat16" and qwen[qwen.index("--dtype") + 1] == "half"


def test_schema_blocks_feature_names_as_action():
    rules = schema({**CFG, "reply_style": "nested"}, list(load_features(CFG)))
    assert rules["properties"]["action"]["enum"] == CFG["actions"]
    flat = schema(CFG, list(load_features(CFG)))["properties"]["action"]["enum"]
    assert "read_text" in flat and "run_feature" not in flat and "answer" in flat
    blind = schema(CFG, list(load_features(CFG)), has_image=False)["properties"]["action"]["enum"]
    assert "answer" not in blind and "unknown" in blind


def test_run_remote_against_fake_server(tmp_path, monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr("router_bench.remote.base_url", lambda cfg: f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr("router_bench.remote.gpu_used_gb", lambda: {"gpus": ["fake"], "gpu_used_gb": 1.0})
    monkeypatch.setattr("router_bench.remote.weights_gb", lambda cfg: 2.5)
    from router_bench.inputs import HERE
    summary = run_remote("vllm-test", "awq", HERE / CFG["smoke_csv"], tmp_path, 12.3)
    server.shutdown()
    assert summary["json_valid"] == "10/10" and summary["weights_gb"] == 2.5
    assert SEEN[-1]["response_format"]["type"] == "json_schema" and (tmp_path / "vllm-test" / "results.csv").exists()


def test_qwen35_turns_thinking_off():
    args = command(CFG, "qw-4b")
    assert "--default-chat-template-kwargs" in args and "enable_thinking" in args[-1]
    assert command(CFG, "qw-9b")[command(CFG, "qw-9b").index("--quantization") + 1] == "fp8"


def test_only_the_service_model_has_a_longer_context():
    lengths = {key: command(CFG, key)[command(CFG, key).index("--max-model-len") + 1] for key in CFG["vllm"]["models"]}
    assert lengths.pop("qw-9b") == "8192" and set(lengths.values()) == {"4096"}
