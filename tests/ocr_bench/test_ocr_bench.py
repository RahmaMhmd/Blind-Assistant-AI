import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from PIL import Image

from ocr_bench.data import Item, drop_copies, load_config
from ocr_bench.metrics import cer, normalize, wer, word_scores
from ocr_bench.readers import VlmReader, timed
from ocr_bench.run import run_ocr


def test_normalize_unifies_arabic_forms_and_digits():
    assert normalize("أحمد ـ مكتبة  ٣") == normalize("احمد مكتبه 3")
    assert normalize("FIRE, Hose!") == "fire hose"


def test_cer_wer_and_order_free_words():
    assert cer("كوباية", "كوباية") == 0
    assert wer("a b c", "a x c") == pytest.approx(1 / 3)
    scores = word_scores("بكرة خرطوم FIRE HOSE", "hose fire خرطوم")
    assert scores["precision"] == 1 and scores["recall"] == 0.75


def test_copies_of_evarest_photos_are_dropped():
    cfg = load_config()
    items = [Item("a", Path("a"), "evarest_detection_test", "ar", "بكرة خرطوم", "full"),
             Item("b", Path("b"), "image_test", "ar", "بكره خرطوم", "full"),
             Item("c", Path("c"), "image_test", "ar", "صيدلية", "full")]
    assert [i.id for i in drop_copies(items, cfg)] == ["a", "c"]


class Fake(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        body = json.dumps({"choices": [{"message": {"content": "صيدلية\nPHARMACY"}}]}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def test_vlm_reader_and_run(tmp_path):
    server = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    cfg = load_config()
    router = {"vllm": {"port": server.server_port, "models": {"qw-9b": "m"}}}
    photo = tmp_path / "p.jpg"
    Image.new("RGB", (40, 20), "white").save(photo)
    reader = VlmReader(cfg, router, "qw-9b")
    assert timed(reader, photo)[0] == "صيدلية\nPHARMACY"
    items = [Item("p", photo, "evarest_detection_test", "mixed", "صيدلية pharmacy", "full")]
    summary = run_ocr("t1", "m", reader, items, tmp_path, {})
    assert summary["f1"] == 1 and summary["mixed"]["rows"] == 1
    with pytest.raises(FileExistsError):
        run_ocr("t1", "m", reader, items, tmp_path, {})
    server.shutdown()
