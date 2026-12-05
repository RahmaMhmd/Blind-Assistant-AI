import json
import time
import urllib.error
import urllib.request
import uuid

from src.service.speech.constants import API_PREFIX, AUDIO_FIELD, CLASSIFY_ROUTE, TRANSCRIBE_ROUTE

WAV_TYPE = "audio/wav"


def multipart(field: str, filename: str, payload: bytes, fields: dict) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
             for k, v in fields.items()]
    head = (f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
            f"Content-Type: {WAV_TYPE}\r\n\r\n").encode()
    body = b"".join(parts) + head + payload + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


class ServiceClient:
    def __init__(self, base_url: str, timeout: float):
        self.base = base_url.rstrip("/") + API_PREFIX
        self.timeout = timeout

    def _send(self, request: urllib.request.Request) -> tuple[int, dict, float]:
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as reply:
                status, raw = reply.status, reply.read()
        except urllib.error.HTTPError as error:
            status, raw = error.code, error.read()
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            return 0, {"error": str(error)}, (time.perf_counter() - started) * 1000
        elapsed = (time.perf_counter() - started) * 1000
        try:
            return status, json.loads(raw), elapsed
        except ValueError:
            return status, {"error": "reply is not json"}, elapsed

    def transcribe(self, payload: bytes, language: str, name: str = "clip.wav"):
        body, kind = multipart(AUDIO_FIELD, name, payload, {"language": language})
        request = urllib.request.Request(self.base + TRANSCRIBE_ROUTE, body, {"Content-Type": kind})
        return self._send(request)

    def classify(self, text: str, language: str):
        body = json.dumps({"text": text, "language": language}).encode()
        request = urllib.request.Request(self.base + CLASSIFY_ROUTE, body, {"Content-Type": "application/json"})
        return self._send(request)
