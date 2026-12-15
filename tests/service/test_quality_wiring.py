import base64

from fastapi.testclient import TestClient

from src.contracts import ErrorCode
from src.imagequality.assess import measure
from src.imagequality.thresholds import Thresholds
from src.service.main import build_quality_gate, create_app
from src.service.registry import HandlerRegistry
from src.service.runtime.quality_gate import QualityGate
from src.service.settings import ServiceSettings
from tests.quality.support import blurred_image, encode, noisy_image
from tests.service.support import OCR_PATH, StubHandler, stub_result

LONG_SIDE = 200
MIN_BRIGHTNESS = 40.0


async def succeed():
    return stub_result(0.9)


def make_gate() -> QualityGate:
    sharp = measure(encode(noisy_image()), LONG_SIDE).sharpness
    blur = measure(encode(blurred_image()), LONG_SIDE).sharpness
    thresholds = Thresholds(
        long_side=LONG_SIDE,
        min_sharpness=(sharp + blur) / 2,
        min_brightness=MIN_BRIGHTNESS,
    )

    return QualityGate(thresholds)


def client_with_gate() -> TestClient:
    app = create_app(ServiceSettings(), HandlerRegistry([StubHandler(succeed)]))
    app.state.quality_gate = make_gate()

    return TestClient(app, raise_server_exceptions=False)


def body_for(image: bytes) -> dict:
    return {"imageBase64": "data:image/jpeg;base64," + base64.b64encode(image).decode()}


def test_gate_is_off_by_default():
    assert build_quality_gate(ServiceSettings()) is None


def test_gate_is_built_from_configured_thresholds(tmp_path):
    path = tmp_path / "thresholds.json"
    path.write_text(
        '{"long_side": 640, "min_sharpness": 1.0, "min_brightness": 1.0}',
        encoding="utf-8",
    )

    gate = build_quality_gate(ServiceSettings(image_quality_thresholds_path=str(path)))

    assert isinstance(gate, QualityGate)


def test_blurry_image_is_rejected_before_the_model_runs():
    response = client_with_gate().post(OCR_PATH, json=body_for(encode(blurred_image())))

    assert response.status_code != 200
    assert response.json()["errorCode"] == ErrorCode.IMAGE_BLURRY.value


def test_sharp_image_passes_the_gate():
    response = client_with_gate().post(OCR_PATH, json=body_for(encode(noisy_image())))

    assert response.status_code == 200