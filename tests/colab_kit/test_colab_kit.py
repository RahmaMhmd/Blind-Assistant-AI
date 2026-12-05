
import pytest

from colab_kit.html import clock, render
from colab_kit.model import convert_command, serving_card
from colab_kit.panel import Panel
from colab_kit.monitor import count_requests
from colab_kit.prepare import find_root, install_commands
from colab_kit.serve import service_env, wait_ready
from colab_kit.settings import load_settings
from colab_kit.tunnel import find_url


def state(**extra):
    base = {"title": "T", "step": "s", "percent": 40, "mode": "run", "elapsed": 65, "lines": ["a<b"]}
    return {**base, **extra}


def test_clock_formats_minutes():
    assert clock(65) == "01:05"


def test_render_escapes_and_shows_percent():
    page = render(state())
    assert "a&lt;b" in page and "width:40%" in page and "01:05" in page


def test_render_stops_motion_when_done():
    assert "fill still" in render(state(mode="done"))


def test_panel_reads_percent_from_log():
    shown = []
    panel = Panel("x", show=shown.append)
    panel.log("download 37% done")
    assert panel.state["percent"] == 37.0


def test_panel_marks_failure():
    shown = []
    with pytest.raises(ValueError):
        with Panel("x", show=shown.append):
            raise ValueError("boom")
    assert shown[-1]["mode"] == "fail"


def test_every_model_name_is_a_valid_card_name():
    cfg = load_settings()
    for entry in cfg["models"].values():
        assert serving_card(entry, cfg["serving_version"])["name"] == entry["name"]
        assert "--quantization" in convert_command(entry, cfg, "out")


def test_find_root_needs_src(tmp_path):
    (tmp_path / "repo" / "src").mkdir(parents=True)
    assert find_root(tmp_path).name == "repo"
    with pytest.raises(FileNotFoundError):
        find_root(tmp_path / "empty")


def test_install_commands_cover_requirements(tmp_path):
    cfg = load_settings()
    assert len(install_commands(cfg, tmp_path)) == len(cfg["requirements"]) + 1


def test_service_env_sets_model_and_rules(tmp_path):
    env = service_env(load_settings(), tmp_path, "rules.csv")
    assert env["AI_ASR_MODEL_PATH"] == str(tmp_path) and env["AI_INTENT_RULES_PATH"] == "rules.csv"


def test_wait_ready_fails_when_process_dies():
    with pytest.raises(RuntimeError):
        wait_ready("http://127.0.0.1:9", 5, 0.1, lambda: False)


def test_find_url_reads_tunnel_log():
    pattern = load_settings()["tunnel"]["url_pattern"]
    assert find_url("x https://abc-12.trycloudflare.com y", pattern) == "https://abc-12.trycloudflare.com"
    assert find_url("nothing", pattern) is None


def test_count_requests_reads_access_log():
    lines = ['"POST /api/v1/audio/transcribe HTTP/1.1" 200', '"POST /api/v1/intent/classify HTTP/1.1" 200',
             '"GET /health HTTP/1.1" 200']
    assert count_requests(lines) == {"asr": 1, "intent": 1}
