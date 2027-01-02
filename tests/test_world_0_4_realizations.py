# SPDX-License-Identifier: Apache-2.0
"""Generic livingproof-world/0.4 realization dispatch (#443).

Phase A (hallway-open 0.3.0-0.8.0) and Phase B (stairs-straight, ramp-ada,
ramp-industrial, floor-uneven 0.1.0) specs are copied unchanged from
livingproof-worlds 2.5.0 into tests/fixtures/worlds-2.5.0. They are built through
MujocoSimulator.setup exactly as a caller passes them, with no realization file and no
monkeypatched realization directory.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import mujoco
import pytest
from world_fixtures import declared, spec

from livingproof_sim_mujoco import realization
from livingproof_sim_mujoco.simulator import MujocoSimulator

WORLDS_250 = Path(__file__).resolve().parent / "fixtures" / "worlds-2.5.0"
PROVENANCE_250 = json.loads((WORLDS_250 / "PROVENANCE.json").read_text())

PHASE_A = tuple(f"hallway-open/0.{minor}.0/world.json" for minor in range(3, 9))
PHASE_B = (
    "stairs-straight/0.1.0/world.json",
    "ramp-ada/0.1.0/world.json",
    "ramp-industrial/0.1.0/world.json",
    "floor-uneven/0.1.0/world.json",
)
NEW_WORLDS = PHASE_A + PHASE_B


def _load_250(name: str) -> tuple[dict, str]:
    raw = (WORLDS_250 / name).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == PROVENANCE_250["files"][name]["sha256"], name
    return json.loads(raw), digest


def _setup(world: dict, digest: str, **extra) -> MujocoSimulator:
    sim = MujocoSimulator()
    sim.setup({"trial": "t", "robot": "probe", "world": {"spec": world, "sha256": digest}, **extra})
    return sim


def test_the_new_world_fixtures_are_the_ten_livingproof_world_0_4_specs():
    assert sorted(PROVENANCE_250["files"]) == sorted(NEW_WORLDS)
    for name in NEW_WORLDS:
        world, _ = _load_250(name)
        assert world["format"] == "livingproof-world/0.4", name
        with pytest.raises(realization.Unsupported, match="no MuJoCo realization"):
            realization.load_realization(world["id"], world["content_version"])


@pytest.mark.parametrize("name", NEW_WORLDS)
def test_phase_a_and_b_worlds_compile_through_the_generic_0_4_realization(name):
    world, digest = _load_250(name)
    xml = realization.to_mjcf(world, **declared(world, digest))
    model = realization.compile_model(xml)
    for geom_name in realization.geom_world_names(world):
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name) >= 0, geom_name
    explicit = realization.to_mjcf(
        world,
        **declared(world, digest),
        realization=realization.default_realization(world["id"], world["content_version"]),
    )
    assert xml == explicit


@pytest.mark.parametrize("name", NEW_WORLDS)
def test_phase_a_and_b_worlds_set_up_and_step_in_the_simulator(name):
    world, digest = _load_250(name)
    sim = _setup(world, digest)
    observations = sim.run({"name": "probe", "steps": 20})
    assert len(observations) == 21
    sim.stop()


@pytest.mark.parametrize("name", ("stairs-straight/0.1.0/world.json", "ramp-ada/0.1.0/world.json"))
def test_elevated_start_places_in_phase_b_worlds_are_accepted(name):
    world, digest = _load_250(name)
    starts = [p["name"] for p in world["places"] if p["type"] == "pose"]
    assert starts
    for start in starts:
        sim = _setup(world, digest, start=start)
        assert len(sim.run({"name": "probe", "steps": 5})) == 6
        sim.stop()


def _synthetic_0_4() -> tuple[dict, str]:
    """A valid livingproof-world/0.4 world no release ships: renamed, with extra terrain."""
    world, _ = _load_250("floor-uneven/0.1.0/world.json")
    world = copy.deepcopy(world)
    world["id"] = "synthetic-phase-c"
    world["content_version"] = "3.1.4"
    world["title"] = "Synthetic livingproof-world/0.4 world"
    floor = next(g for g in world["geometry"] if g["role"] == "floor")
    cx, cy, cz = floor["centre"]
    world["geometry"].append(
        {
            "name": "synthetic-threshold",
            "type": "box",
            "role": "threshold",
            "centre": [cx, cy, 0.02],
            "size": [0.1, 0.6, 0.04],
        }
    )
    raw = json.dumps(world, sort_keys=True).encode()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def test_an_arbitrary_valid_0_4_world_is_realized_without_per_version_boilerplate():
    world, digest = _synthetic_0_4()
    assert world["format"] == "livingproof-world/0.4"
    with pytest.raises(realization.Unsupported, match="no MuJoCo realization"):
        realization.load_realization(world["id"], world["content_version"])
    resolved = realization.resolve_realization(world, world["id"], world["content_version"])
    assert resolved == realization.default_realization("synthetic-phase-c", "3.1.4")
    model = realization.compile_model(realization.to_mjcf(world, **declared(world, digest)))
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "synthetic-threshold") >= 0
    sim = _setup(world, digest)
    assert len(sim.run({"name": "probe", "steps": 10})) == 11
    sim.stop()


def test_a_0_4_world_that_breaks_the_format_is_still_unsupported():
    world, digest = _synthetic_0_4()
    world["geometry"][-1]["role"] = "lava"
    with pytest.raises(realization.Unsupported) as info:
        realization.to_mjcf(world, **declared(world, digest))
    assert "no MuJoCo realization" not in str(info.value)


def test_the_generic_0_4_realization_still_refuses_a_spec_the_caller_did_not_name():
    world, digest = _load_250("hallway-open/0.3.0/world.json")
    with pytest.raises(realization.Mismatch, match="MISMATCH"):
        realization.to_mjcf(world, world_id="hallway-open", world_version="0.4.0", sha256=digest)


@pytest.mark.parametrize(
    "name, version",
    [("hallway-open/0.2.0/world.json", "0.99.0"), ("hallway-corner/0.3.0/world.json", "0.99.0")],
)
def test_legacy_formats_without_a_shipped_realization_stay_unsupported(name, version):
    world, digest = spec(name)
    world = copy.deepcopy(world)
    world["content_version"] = version
    assert world["format"] != "livingproof-world/0.4"
    with pytest.raises(realization.Unsupported, match="no MuJoCo realization"):
        realization.to_mjcf(world, world_id=world["id"], world_version=version, sha256=digest)


def test_a_shipped_realization_wins_over_the_generic_0_4_default():
    world, _ = spec("hallway-open/0.2.0/world.json")
    found = realization.resolve_realization(world, "hallway-open", "0.2.0")
    assert found == realization.load_realization("hallway-open", "0.2.0")
