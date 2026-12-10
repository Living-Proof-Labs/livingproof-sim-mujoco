# SPDX-License-Identifier: Apache-2.0
"""Guard against vendoring world specs again (#381).

World specs and schemas live in livingproof-worlds. This package keeps only the
MuJoCo realizations, and each declares the spec it builds.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import tomllib

from packaging.requirements import Requirement
import pytest
from test_wheel_metadata import wheel, wheel_names, world_files  # noqa: F401  (fixture)
from world_fixtures import declared, spec

from livingproof_sim_mujoco import realization

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "livingproof_sim_mujoco"
REALIZATIONS = sorted((PKG / "realizations").glob("*.mujoco.json"))
PINNED_WORLDS = re.compile(r"livingproof-worlds.*(v\d+\.\d+\.\d+|\b[0-9a-f]{40}\b)")
# The pinned-world loader, its pin files and the old conformance-result contract.
FORBIDDEN_TEXT = (
    "release_sha256",
    "robot-capability-specs",
    "pins.json",
    "same-bytes.json",
    "load_fixture",
    "vendored_world",
    "livingproof-world-result",
)
# Deleted outright by #381: world loading, the result emitter and its vendored contract.
REMOVED = (
    "src/livingproof_sim_mujoco/worlds",
    "src/livingproof_sim_mujoco/contract",
    "src/livingproof_sim_mujoco/contract.py",
    "src/livingproof_sim_mujoco/hallway.py",
    "src/livingproof_sim_mujoco/scene.py",
    "tools/hallway.py",
    "tools/pin_contract.py",
)


def test_no_world_release_notes_hallway_world_or_schema_under_src():
    files = [p for p in PKG.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    named = [p for p in files if p.name in ("world.json", "release.json", "notes.md")]
    assert named == []
    dirs = [p for p in PKG.rglob("*") if p.is_dir()]
    hallway = [p for p in dirs if p.parent.name == "worlds" and p.name.startswith("hallway-")]
    assert hallway == []
    assert [p for p in dirs if p.name == "schema"] == []


def test_world_loading_and_result_contract_paths_are_gone():
    assert [path for path in REMOVED if (ROOT / path).exists()] == []


def test_the_world_schema_validator_is_not_a_dependency():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    names = [Requirement(r).name for r in data["project"]["dependencies"]]
    for group in data.get("dependency-groups", {}).values():
        names += [Requirement(r).name for r in group if isinstance(r, str)]
    assert "jsonschema" not in names


def test_no_src_file_pins_livingproof_worlds_or_names_the_old_contract():
    hits = []
    for path in sorted(p for p in (ROOT / "src").rglob("*") if p.is_file()):
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if PINNED_WORLDS.search(line) or any(word in line for word in FORBIDDEN_TEXT):
                hits.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()}")
    assert hits == []


def test_every_realization_declares_its_world_spec():
    assert REALIZATIONS, "no realization files"
    for path in REALIZATIONS:
        document = json.loads(path.read_text())
        for key in ("world_id", "world_version", "world_format"):
            assert isinstance(document.get(key), str) and document[key], (path.name, key)
        assert path.name == f"{document['world_id']}-{document['world_version']}.mujoco.json"


@pytest.mark.parametrize(
    "field, value",
    [("id", "hallway-other"), ("content_version", "9.9.9"), ("format", "livingproof-world/0.3")],
)
@pytest.mark.parametrize("path", REALIZATIONS, ids=lambda p: p.name)
def test_translation_refuses_a_spec_with_another_id_version_or_format(path, field, value):
    given = json.loads(path.read_text())
    name = f"{given['world_id']}/{given['world_version']}/world.json"
    world, digest = spec(name)
    world = copy.deepcopy(world)
    world[field] = value
    with pytest.raises(realization.Mismatch, match="MISMATCH: the realization builds"):
        realization.to_mjcf(world, **declared(world, digest), realization=given)


def test_built_wheel_lists_no_world_json(wheel):  # noqa: F811
    assert world_files(wheel_names(wheel), files=("world.json",)) == []
