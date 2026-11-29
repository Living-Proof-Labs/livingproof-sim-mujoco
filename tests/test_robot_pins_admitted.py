# SPDX-License-Identifier: Apache-2.0
"""Vera review check (#245): every exact pin a robot release declares is admitted by the built wheel.

The robots' real requirements never reach this repository's resolver: ``tool.uv.dependency-metadata``
replaces them with ranges, so ``uv lock`` here stayed green while unitree-g1, unitree-go1 and
booster-t1 could not resolve any release after v3.9.7. This reads the installed robot
releases' own ``Requires-Dist`` (the ``robots`` group installs them) and checks each exact pin
against the built wheel's requirements, for the extras that robot asks for, on Python 3.11 and
3.12. It runs offline and is not limited to the media extra: a future exact pin in the base
dependencies (mujoco, jsonschema, numpy) that a robot pins differently fails here too.
"""

import email
from importlib.metadata import PackageNotFoundError, distribution
import os
from pathlib import Path
import subprocess
import zipfile

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
import pytest

ROOT = Path(__file__).resolve().parents[1]
SELF = "livingproof-sim-mujoco"
ROBOTS = ("livingproof-unitree-g1", "livingproof-unitree-go1", "livingproof-booster-t1")
PYTHONS = (("3.11", "3.11.14"), ("3.12", "3.12.14"))


def _environment(python, full, extra):
    environment = default_environment()
    environment.update(
        python_version=python,
        python_full_version=full,
        sys_platform="linux",
        platform_system="Linux",
        platform_machine="x86_64",
        extra=extra,
    )
    return environment


def _applies(requirement, python, full, extras):
    if requirement.marker is None:
        return True
    return any(
        requirement.marker.evaluate(_environment(python, full, extra)) for extra in ("", *extras)
    )


@pytest.fixture(scope="module")
def wheel_requirements(tmp_path_factory):
    wheel = os.environ.get("TEST_WHEEL")
    if not wheel:
        out = tmp_path_factory.mktemp("robot-pins-wheel")
        subprocess.run(["uv", "build", "--wheel", "--out-dir", str(out)], check=True, cwd=ROOT)
        wheel = next(out.glob("*.whl"))
    with zipfile.ZipFile(Path(wheel)) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
        metadata = email.message_from_bytes(archive.read(name))
    return [Requirement(item) for item in metadata.get_all("Requires-Dist")]


def _robot(name):
    try:
        return distribution(name)
    except PackageNotFoundError:
        pytest.fail(
            f"{name} is not installed; run uv sync --locked (default groups include robots)"
        )


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize(("python", "full"), PYTHONS)
def test_every_exact_robot_pin_is_admitted_by_the_built_wheel(
    wheel_requirements, robot, python, full
):
    requirements = [Requirement(item) for item in _robot(robot).requires or []]
    (own,) = [r for r in requirements if canonicalize_name(r.name) == SELF]
    extras = tuple(sorted(own.extras))
    checked, refused = 0, []
    for pin in requirements:
        if canonicalize_name(pin.name) == SELF or not _applies(pin, python, full, ()):
            continue
        exact = [s.version for s in pin.specifier if s.operator == "=="]
        if not exact:
            continue
        for ours in wheel_requirements:
            if canonicalize_name(ours.name) != canonicalize_name(pin.name):
                continue
            if not _applies(ours, python, full, extras):
                continue
            checked += 1
            if not ours.specifier.contains(exact[0], prereleases=True):
                refused.append(f"{robot} pins {pin} but {SELF}[{','.join(extras)}] requires {ours}")
    assert not refused, "\n".join(refused)
    # imageio comes through the media extra every robot requests; it must have been compared.
    assert checked >= 1, (robot, python)


def test_the_robots_still_ask_for_the_media_extra_and_pin_imageio():
    """If a robot drops the pin or the extra, the check above would pass vacuously."""
    for robot in ROBOTS:
        requirements = [Requirement(item) for item in _robot(robot).requires or []]
        (own,) = [r for r in requirements if canonicalize_name(r.name) == SELF]
        assert "media" in own.extras, robot
        assert any(
            canonicalize_name(r.name) == "imageio" and any(s.operator == "==" for s in r.specifier)
            for r in requirements
        ), robot
