import base64
import io

import pytest
import yaml
from PIL import Image

from src.contracts import ErrorCode, InferenceFeature, SceneDescriptionResult
from src.contracts.results import SceneStatus
from src.service.errors.exceptions import ModelServiceError
from src.service.handlers.defaults import default_handlers
from src.service.handlers.scene import SceneHandler
from src.service.scene.photo import shrink_photo
from src.service.scene.settings import SceneSettings
from src.service.scene.words import SceneWords
from tests.scene.conftest import jpeg


def test_request_follows_settings(vllm, post_scene):
    vllm.reply("ok", "office")
    post_scene(vlm_model="team/model", max_tokens=33, image_max_side=16)
    sent = vllm.request
    system, user = sent["messages"]
    uri = user["content"][0]["image_url"]["url"]
    photo = Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))

    assert vllm.path == "/v1/chat/completions"
    assert (sent["model"], sent["max_tokens"], sent["temperature"]) == (
        "team/model",
        33,
        0,
    )
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    places = ", ".join(SceneWords(SceneSettings().words_path).places)
    prompt = SceneSettings().prompt_path.read_text("utf-8")
    assert system["content"] == prompt.replace("{places}", places)
    assert places in system["content"]
    assert max(photo.size) == 16
    grammar = sent["structured_outputs"]["grammar"]
    assert "response_format" not in sent
    assert '"kitchen"' in grammar and '"blurry"' in grammar


def test_photo_is_turned_upright():
    sideways = jpeg(40, 20, orientation=6)

    assert Image.open(io.BytesIO(shrink_photo(sideways, 100, 90))).size == (20, 40)


def test_unreadable_photo_is_rejected():
    with pytest.raises(ModelServiceError) as caught:
        shrink_photo(b"\xff\xd8\xffsample", 100, 90)

    assert caught.value.error_code is ErrorCode.UNSUPPORTED_IMAGE_FORMAT


def test_service_uses_the_real_handler_by_default():
    scene = [
        item
        for item in default_handlers()
        if item.feature is InferenceFeature.SCENE_DESCRIPTION
    ]

    assert [type(item) for item in scene] == [SceneHandler]


def test_result_without_status_still_reads():
    old = {"description": "x", "detectedObjects": [], "confidence": 0.9}

    assert SceneDescriptionResult.model_validate(old).status is SceneStatus.OK


def test_rubric_covers_the_four_criteria():
    path = SceneSettings().prompt_path.with_name("rubric.yaml")
    rubric = yaml.safe_load(path.read_text("utf-8"))

    assert set(rubric["criteria"]) == {"clear", "short", "natural", "honest"}
    assert rubric["scale"] == {"min": 1, "max": 5}
    assert all({1, 3, 5} <= set(item) for item in rubric["criteria"].values())
