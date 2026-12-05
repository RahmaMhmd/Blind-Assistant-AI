import json
import shutil
from pathlib import Path

import pytest

from scripts.artifact_hash import artifact_sha256
from scripts.update_placement import apply
from src.placement.build import load_sources

FEATURE = "speech_recognition"
ROLE = "primary"
HEX_LENGTH = 64


@pytest.fixture
def root(tmp_path):
    shutil.copytree("placement", tmp_path / "placement")
    return tmp_path


@pytest.fixture
def artifact(tmp_path):
    folder = tmp_path / "artifact"
    folder.mkdir()
    (folder / "model.bin").write_bytes(b"weights")
    return folder


def test_only_version_sha_and_notes_lines_change(root, artifact):
    path = root / "placement/features" / f"{FEATURE}.json"
    before = path.read_text(encoding="utf-8").splitlines()
    apply(FEATURE, ROLE, artifact, "v1-test", "measured elsewhere", root)
    after = path.read_text(encoding="utf-8").splitlines()
    changed = [line for old, line in zip(before, after) if old != line]

    assert len(before) == len(after) and len(changed) == 3
    assert json.loads("\n".join(after))["primary"]["sha256"] == artifact_sha256(artifact)


def test_result_still_passes_the_repository_checks_and_stays_tentative(root, artifact):
    apply(FEATURE, ROLE, artifact, "v1-test", "", root)
    entry = load_sources(root).features[FEATURE]

    assert entry.status.value == "tentative"
    assert len(entry.primary.sha256) == HEX_LENGTH


def test_version_longer_than_32_characters_is_refused(root, artifact):
    with pytest.raises(ValueError):
        apply(FEATURE, ROLE, artifact, "v" * 33, "", root)


def test_folder_hash_changes_when_a_file_changes(artifact):
    first = artifact_sha256(artifact)
    (artifact / "model.bin").write_bytes(b"other")

    assert artifact_sha256(artifact) != first


def test_hash_is_stable_for_the_same_content(artifact):
    assert artifact_sha256(artifact) == artifact_sha256(Path(artifact))
