from pathlib import Path

import pytest

from src.placement.build import load_sources
from src.service.scene.settings import SceneSettings

ROOT = Path(__file__).resolve().parents[2]
OLD_MODEL = "qwen2.5-vl-7b-instruct"


@pytest.fixture
def scene(monkeypatch):
    for key in ("AI_SCENE_VLM_MODEL", "AI_SCENE_MODEL_NAME", "AI_SCENE_MODEL_VERSION"):
        monkeypatch.delenv(key, raising=False)
    return SceneSettings(_env_file=None)


@pytest.mark.parametrize("feature", ["scene_description", "visual_question"])
def test_registry_primary_is_the_model_the_scene_service_asks(feature, scene):
    primary = load_sources(ROOT).features[feature].primary
    assert primary.name == scene.vlm_model.split("/")[-1].lower()
    assert primary.version == scene.model_version
    assert primary.license.source_url.endswith(scene.vlm_model)
    assert scene.model_name.endswith(primary.name)


@pytest.mark.parametrize("feature", ["scene_description", "visual_question"])
def test_old_model_stays_only_as_history(feature):
    entry = load_sources(ROOT).features[feature]
    assert OLD_MODEL in {item.name for item in entry.considered}
    assert OLD_MODEL not in {entry.primary.name, getattr(entry.fallback, "name", None)}
