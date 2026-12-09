# SPDX-License-Identifier: Apache-2.0
"""The distributed media extra must enforce the patched Pillow floor."""

import email
import os
from pathlib import Path
import subprocess
import tomllib
import zipfile

from packaging.requirements import Requirement
import pytest


@pytest.fixture(scope="module")
def metadata(tmp_path_factory):
    wheel = os.environ.get("TEST_WHEEL")
    if not wheel:
        out = tmp_path_factory.mktemp("wheel")
        subprocess.run(["uv", "build", "--wheel", "--out-dir", str(out)], check=True)
        wheel = next(out.glob("*.whl"))
    with zipfile.ZipFile(Path(wheel)) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
        return email.message_from_bytes(archive.read(name))


def test_python_support_and_no_optional_extras(metadata):
    assert metadata["Requires-Python"] == ">=3.11"
    assert metadata.get_all("Provides-Extra") is None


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
