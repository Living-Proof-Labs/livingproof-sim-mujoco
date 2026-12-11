# SPDX-License-Identifier: Apache-2.0
"""The legacy robot composition adapter stays deleted (#390).

World composition is ``realization.to_mjcf``. The simulator attaches the caller's
MJCF and checks the names that model declares. Nothing here recovers a robot
model by replacing ``MjSpec.compile``.
"""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "livingproof_sim_mujoco"

# Each string is a piece of the removed adapter. A source file that contains one
# has brought that piece back.
LEGACY_SOURCE = (
    "def place(",
    "def attach_world(",
    "def require_composed(",
    "def add_world(",
    "def place_pose(",
    "MjSpec.compile =",
    "mj_saveLastXML",
    "robot.scene(",
    "robot.controller(",
    "robot.initial_state(",
    "robot.base_body(",
)

LEGACY_DOCS = (
    "compose.place",
    "attach_world",
    "place_pose",
    "require_composed",
    "MjSpec.compile",
)


def test_compose_module_stays_deleted():
    assert not (SRC / "compose.py").exists()
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("livingproof_sim_mujoco.compose")


@pytest.mark.parametrize("needle", LEGACY_SOURCE)
def test_package_source_has_no_legacy_composition_adapter(needle):
    hits = []
    for path in sorted(SRC.rglob("*.py")):
        if needle in path.read_text():
            hits.append(path.relative_to(ROOT).as_posix())
    assert hits == [], f"{needle!r} is back in {hits}"


@pytest.mark.parametrize("needle", LEGACY_DOCS)
def test_manual_does_not_document_the_legacy_adapter(needle):
    hits = []
    for path in sorted((ROOT / "docs").rglob("*.md")):
        if needle in path.read_text():
            hits.append(path.relative_to(ROOT).as_posix())
    assert hits == [], f"{needle!r} is documented in {hits}"


def test_package_does_not_read_a_robot_lock_or_scene_walls():
    """Nothing in this package reads the robot repository's lock or scene walls."""
    for path in SRC.rglob("*.py"):
        text = path.read_text()
        assert "verification.lock.json" not in text, path
        assert "scene.walls" not in text, path
        assert re.search(r"\.scene\([^)]*\)\.walls", text) is None, path
