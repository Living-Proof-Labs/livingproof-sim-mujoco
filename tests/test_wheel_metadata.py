# SPDX-License-Identifier: Apache-2.0
"""Built wheel metadata and contents: requirements, the media extra, and no vendored world files."""

import email
import os
from pathlib import Path
import subprocess
import tomllib
import zipfile

from packaging.requirements import Requirement
import pytest


# World specs and their release manifests live in livingproof-worlds, never in the wheel.
WORLD_FILES = ("world.json", "release.json")


@pytest.fixture(scope="module")
def wheel(tmp_path_factory) -> Path:
    """The wheel under test: TEST_WHEEL (the packaging run) or a fresh ``uv build``."""
    built = os.environ.get("TEST_WHEEL")
    if not built:
        out = tmp_path_factory.mktemp("wheel")
        subprocess.run(["uv", "build", "--wheel", "--out-dir", str(out)], check=True)
        built = next(out.glob("*.whl"))
    return Path(built)


def wheel_names(wheel: Path) -> list[str]:
    with zipfile.ZipFile(wheel) as archive:
        return archive.namelist()


def world_files(names: list[str], files=WORLD_FILES) -> list[str]:
    return [n for n in names if n.rsplit("/", 1)[-1] in files]


@pytest.fixture(scope="module")
def metadata(wheel):
    with zipfile.ZipFile(wheel) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
        return email.message_from_bytes(archive.read(name))


def test_wheel_has_no_world_or_release_file_and_ships_the_realizations(wheel):
    names = wheel_names(wheel)
    assert world_files(names) == []
    assert "livingproof_sim_mujoco/realizations/hallway-open-0.1.0.mujoco.json" in names


def test_python_support_and_only_the_media_extra(metadata):
    """The one extra is "media", and it adds only PyAV for the optional screencast (#395)."""
    assert metadata["Requires-Python"] == ">=3.12"
    assert metadata.get_all("Provides-Extra") == ["media"]
    extra_only = [
        Requirement(r) for r in metadata.get_all("Requires-Dist") if "extra" in r.split(";", 1)[-1]
    ]
    assert [r.name for r in extra_only] == ["av"]
    assert extra_only[0].marker.evaluate({"extra": "media"})
    assert not extra_only[0].marker.evaluate({"extra": ""})


def test_built_wheel_requires_a_numpy_range_robot_repos_can_resolve(metadata):
    requirements = [Requirement(r) for r in metadata.get_all("Requires-Dist")]
    numpy = [r for r in requirements if r.name.lower() == "numpy" and r.marker is None]
    assert len(numpy) == 1
    specifier = numpy[0].specifier
    assert not any(item.operator in ("==", "===") for item in specifier), str(specifier)
    for version in ("2.4.6", "2.5.4", "2.5.5"):
        assert specifier.contains(version), version
    assert not specifier.contains("3.0.0")


def test_common_build_and_runtime_use_same_pypi_requirement(metadata):
    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    runtime = map(Requirement, metadata.get_all("Requires-Dist"))
    build = map(Requirement, project["build-system"]["requires"])
    declared_runtime = map(Requirement, project["project"]["dependencies"])
    (runtime_common,) = [value for value in runtime if value.name == "livingproof-common"]
    (build_common,) = [value for value in build if value.name == runtime_common.name]
    (declared_common,) = [value for value in declared_runtime if value.name == runtime_common.name]
    assert runtime_common == build_common == declared_common
    assert runtime_common.url is None
    assert runtime_common.marker is None
