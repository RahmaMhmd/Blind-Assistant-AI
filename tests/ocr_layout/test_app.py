from fastapi.testclient import TestClient

from src.ocr_layout.app import create_app, run_pipeline
from tests.ocr_layout.test_page_blocks import DOC_PAGE


class FakeResult:
    def __init__(self, res):
        self.json = {"res": res}


class FakePipeline:
    def __init__(self, res=None):
        self.res = res
        self.seen = None

    def predict(self, path):
        self.seen = path
        if self.res is None:
            return []
        return [FakeResult(self.res)]


def res_payload():
    return {
        "parsing_res_list": DOC_PAGE,
        "layout_det_res": {"boxes": [{"score": 0.6}, {"score": 0.8}]},
    }


def test_layout_endpoint_returns_blocks_and_confidence():
    pipeline = FakePipeline(res_payload())
    client = TestClient(create_app(pipeline))

    response = client.post("/layout", content=b"\xff\xd8jpeg")

    assert response.status_code == 200
    body = response.json()
    assert body["blocks"][0] == {"blockType": "heading", "text": "أنواع الخط العربي"}
    assert body["confidence"] == 0.7


def test_empty_body_is_rejected():
    client = TestClient(create_app(FakePipeline(res_payload())))

    assert client.post("/layout", content=b"").status_code == 400


def test_no_result_returns_no_blocks():
    assert run_pipeline(FakePipeline(None), b"img") == {"blocks": [], "confidence": 0.0}


def test_image_is_written_to_a_file_for_the_pipeline():
    pipeline = FakePipeline(None)
    run_pipeline(pipeline, b"img")

    assert pipeline.seen.endswith("page.jpg")