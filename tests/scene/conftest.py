import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.contracts import InferenceFeature
from src.service.handlers.scene import SceneHandler
from src.service.main import create_app
from src.service.registry import HandlerRegistry
from src.service.routes.paths import infer_path
from src.service.scene.settings import SceneSettings
from src.service.scene.vlm_client import VlmSceneClient
from src.service.settings import ServiceSettings
from tests.helpers import image_body

SCENE_PATH = infer_path(InferenceFeature.SCENE_DESCRIPTION)


class FakeVllm:
    """a local server that answers like vllm and keeps the last request"""

    def __init__(self):
        self.status = 200
        self.content = ""
        self.model = None
        self.raw = None
        self.delay = 0.0
        self.request = None
        self.second_request = None
        self.dangers = "[]"
        self.finish = "stop"
        self.path = None
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                size = int(self.headers["Content-Length"])
                asked = json.loads(self.rfile.read(size))
                second = "one by one" in asked["messages"][0]["content"]
                if second:
                    fake.second_request = asked
                else:
                    fake.request = asked
                fake.path = self.path
                time.sleep(fake.delay)
                self.send_response(fake.status)
                self.end_headers()
                try:
                    self.wfile.write(fake.body(asked, second))
                except OSError:
                    pass

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def body(self, asked: dict, second: bool) -> bytes:
        if self.raw is not None:
            return self.raw

        return json.dumps(
            {
                "model": self.model or asked["model"],
                "choices": [
                    {
                        "message": {"content": self.dangers if second else self.content},
                        "finish_reason": self.finish,
                    }
                ],
            }
        ).encode()

    def reply(self, status: str, place: str = "kitchen", **more) -> None:
        empty = {"hazards": [], "things": []}
        self.content = json.dumps({"status": status, "place": place, **empty, **more})

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def vllm():
    server = FakeVllm()
    yield server
    server.close()


@pytest.fixture
def post_scene(vllm):
    def send(**overrides):
        cfg = SceneSettings(**{"vlm_base_url": vllm.url, **overrides})
        handler = SceneHandler(VlmSceneClient(cfg), cfg)
        app = create_app(ServiceSettings(), HandlerRegistry([handler]))
        client = TestClient(app, raise_server_exceptions=False)

        return client.post(SCENE_PATH, json=image_body(content=jpeg()))

    return send


def jpeg(width: int = 40, height: int = 20, orientation: int | None = None) -> bytes:
    photo = Image.new("RGB", (width, height), "white")
    exif = Image.Exif()

    if orientation:
        exif[0x0112] = orientation

    buffer = io.BytesIO()
    photo.save(buffer, format="JPEG", exif=exif)

    return buffer.getvalue()
