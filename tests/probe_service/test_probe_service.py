import json
import threading
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer

from tools.probe_service.client import ServiceClient, multipart
from tools.probe_service.run import OK, main, probe_one
from tools.probe_service.summary import summarize
from tools.probe_service.synthetic import error_cases


class FakeService(BaseHTTPRequestHandler):
    def do_POST(self):
        size = int(self.headers["Content-Length"])
        body = self.rfile.read(size)
        if self.path.endswith("/audio/transcribe"):
            ok = b"RIFF" in body
            reply = {"transcript": "hello"} if ok else {"code": "ERR_BAD_REQUEST"}
            self.answer(200 if ok else 400, reply)
        else:
            self.answer(200, {"intent": "REPEAT"})

    def answer(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def serve():
    server = HTTPServer(("127.0.0.1", 0), FakeService)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}"


def write_clip(path):
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 1600)


def test_multipart_has_audio_and_language():
    body, kind = multipart("audio", "a.wav", b"RIFFdata", {"language": "ar"})
    assert b'name="audio"' in body and b'name="language"' in body
    assert kind.startswith("multipart/form-data; boundary=")


def test_probe_one_reads_transcript_and_intent():
    server, url = serve()
    row = probe_one(ServiceClient(url, 5), {"intent": "REPEAT"}, b"RIFF", "ar")
    server.shutdown()
    assert row["status"] == OK and row["heard"] == "hello" and row["intent_got"] == "REPEAT"


def test_probe_one_keeps_error_status():
    server, url = serve()
    row = probe_one(ServiceClient(url, 5), {}, b"junk", "ar")
    server.shutdown()
    assert row["status"] == "http_400" and "ERR_BAD_REQUEST" in row["error"]


def test_unreachable_service_is_a_failed_row():
    row = probe_one(ServiceClient("http://127.0.0.1:9", 1), {}, b"RIFF", "ar")
    assert row["status"] == "http_0"


def test_error_cases_cover_four_kinds():
    assert set(error_cases()) == {"silent", "too_long", "too_short", "not_audio"}


def test_summary_counts_failures():
    rows = [{"status": OK, "total_ms": 100}, {"status": OK, "total_ms": 300}, {"status": "http_400", "total_ms": 5}]
    result = summarize(rows)
    assert result["failed"] == 1 and result["median_ms"] == 200


def test_main_writes_csv(tmp_path):
    server, url = serve()
    out = tmp_path / "probe.csv"
    sheet = tmp_path / "sheet.csv"
    sheet.write_text("file,intent,condition\nclip.wav,REPEAT,quiet_room\n", encoding="utf-8")
    write_clip(tmp_path / "clip.wav")
    code = main(["--url", url, "--sheet", str(sheet), "--audio-root", str(tmp_path), "--errors",
                 "--out", str(out)])
    server.shutdown()
    assert code == 0 and out.read_text(encoding="utf-8").count("\n") == 6
