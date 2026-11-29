# SPDX-License-Identifier: Apache-2.0
"""The media extra takes ranges, not exact pins, so robot repos can take any simulator release (#245).

Since v3.9.8 the extra pinned ``imageio==2.37.0`` while unitree-g1, unitree-go1 and
booster-t1 pin ``imageio[ffmpeg]==2.38.2`` themselves, so ``uv sync`` could not resolve any
newer sim-mujoco in them. A library extra should only bound its consumers; the development
lock still holds one tested version of each package.
"""

import email
import json
import os
from pathlib import Path
import subprocess
import tomllib
import zipfile

from packaging.requirements import Requirement
from packaging.version import Version
import pytest

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ("imageio", "imageio-ffmpeg", "mcap")
# What the robot repositories pin or lock today, and the neighbours Renovate moves them to.
# unitree-g1, unitree-go1 and booster-t1 pin imageio[ffmpeg]==2.38.2 and lock
# imageio-ffmpeg 0.7.0 and mcap 1.6.0.
ROBOT = {
    "imageio": ["2.38.2", "2.38.3", "2.39.0"],
    "imageio-ffmpeg": ["0.7.0", "0.7.1"],
    "mcap": ["1.6.0", "1.6.1", "1.7.0"],
}
# The versions this repository's lock tests with.
TESTED = {"imageio": "2.37.0", "imageio-ffmpeg": "0.6.0", "mcap": "1.6.0"}
# Below the floor (the oldest release this code was reviewed against) and the next major.
REFUSED = {
    "imageio": ["2.36.1", "3.0.0"],
    "imageio-ffmpeg": ["0.5.1", "1.0.0"],
    "mcap": ["1.5.0", "2.0.0"],
}


def _project():
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _media(name):
    found = [
        Requirement(item)
        for item in _project()["project"]["optional-dependencies"]["media"]
        if Requirement(item).name == name
    ]
    assert len(found) == 1, name
    return found[0]


def _rules():
    return json.loads((ROOT / "renovate.json").read_text(encoding="utf-8"))["packageRules"]


@pytest.mark.parametrize("name", MEDIA)
def test_media_extra_is_a_range_that_admits_the_robot_pins_and_the_tested_version(name):
    specifier = _media(name).specifier
    assert not any(item.operator in ("==", "===") for item in specifier), f"{name}{specifier}"
    for version in [TESTED[name], *ROBOT[name]]:
        assert Version(version) in specifier, (name, version)


@pytest.mark.parametrize("name", MEDIA)
def test_media_extra_keeps_a_floor_and_a_major_ceiling(name):
    specifier = _media(name).specifier
    for version in REFUSED[name]:
        assert Version(version) not in specifier, (name, version)


def test_no_media_requirement_is_an_exact_pin():
    """Any exact pin in the extra breaks a robot that pins the same package differently."""
    for item in _project()["project"]["optional-dependencies"]["media"]:
        requirement = Requirement(item)
        assert not any(s.operator in ("==", "===") for s in requirement.specifier), item


@pytest.mark.parametrize("name", MEDIA)
def test_the_lock_records_the_range_and_one_version_inside_it(name):
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    package = next(p for p in lock["package"] if p["name"] == "livingproof-sim-mujoco")
    (recorded,) = [
        r
        for r in package["metadata"]["requires-dist"]
        if r["name"] == name and r.get("marker") == "extra == 'media'"
    ]
    assert Requirement(f"{name}{recorded['specifier']}").specifier == _media(name).specifier
    (locked,) = [p for p in lock["package"] if p["name"] == name]
    assert locked["version"] == TESTED[name]
    assert Version(locked["version"]) in _media(name).specifier


def test_renovate_updates_the_media_lock_instead_of_rewriting_the_ranges_to_pins():
    """The preset's rangeStrategy pin turned imageio>=2.34 into ==2.37.0 (#197, #245)."""
    for name in MEDIA:
        matching = [
            rule
            for rule in _rules()
            if name in rule.get("matchPackageNames", [])
            and "pep621" in rule.get("matchManagers", [])
            and "project.optional-dependencies" in rule.get("matchDepTypes", [])
        ]
        assert len(matching) == 1, name
        assert matching[0]["rangeStrategy"] == "update-lockfile", name


@pytest.mark.parametrize("name", MEDIA)
def test_no_later_renovate_rule_overrides_the_media_range_strategy(name):
    rules = _rules()
    index = next(i for i, rule in enumerate(rules) if name in rule.get("matchPackageNames", []))
    for rule in rules[index + 1 :]:
        names = rule.get("matchPackageNames")
        assert not ((names is None or name in names) and "rangeStrategy" in rule), name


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


@pytest.mark.parametrize("name", MEDIA)
def test_built_wheel_media_extra_admits_what_the_robots_pin(metadata, name):
    requirements = [Requirement(r) for r in metadata.get_all("Requires-Dist")]
    (requirement,) = [
        r
        for r in requirements
        if r.name.lower() == name and r.marker and r.marker.evaluate({"extra": "media"})
    ]
    assert not any(s.operator in ("==", "===") for s in requirement.specifier), str(requirement)
    for version in ROBOT[name]:
        assert requirement.specifier.contains(version), (name, version)


def test_the_media_range_tests_run_in_the_ci_test_task():
    """CI lists its pytest files one by one, so a new file must be named there."""
    import yaml

    tasks = yaml.safe_load((ROOT / "Taskfile.runtime.yml").read_text(encoding="utf-8"))["tasks"]
    commands = [c for c in tasks["test"]["cmds"] if isinstance(c, str)]
    assert any(
        "pytest" in command and "tests/test_media_extra_ranges.py" in command.split()
        for command in commands
    )


def test_the_media_smoke_resolves_the_built_extra_with_the_robot_imageio_pin():
    """Resolve the real wheel with what the robots pin, so a new exact pin fails the smoke."""
    script = (ROOT / "tools" / "smoke-media.sh").read_text(encoding="utf-8")
    assert '"$wheel[media]" "imageio[ffmpeg]==2.38.2"' in script
