# SPDX-License-Identifier: Apache-2.0
"""livingproof-worlds v1.4.0 hallway-corner 0.2.0 (livingproof-world/0.3) builds from the caller."""

from __future__ import annotations

import math

import mujoco
import pytest
from world_fixtures import PROVENANCE, declared, spec

from livingproof_sim_mujoco import realization

FIXTURE = "hallway-corner/0.2.0/world.json"
# livingproof-worlds v1.4.0, commit 971b39ee845a18c50da627a7410d22e3b98171f9
WORLD_SHA256 = "f398f2705e630750f7b7ef3035ba4b5aed076de1f417165e58540e973150678e"

FORWARD = {
    "name": "forward",
    "from": "end-west",
    "start": "spawn-west",
    "route": "route-forward",
    "finish": "end-north",
}
REVERSE = {
    "name": "reverse",
    "from": "end-north",
    "start": "spawn-north",
    "route": "route-reverse",
    "finish": "end-west",
}


def _world() -> dict:
    world, digest = spec(FIXTURE)
    assert digest == WORLD_SHA256
    assert PROVENANCE["files"][FIXTURE]["tag"] == "v1.4.0"
    return world


def _yaw(model: mujoco.MjModel, name: str) -> float:
    w, _, _, z = model.site(name).quat
    return 2 * math.atan2(float(z), float(w))


def test_v1_4_0_hallway_corner_0_2_0_loads_and_composes_named_places():
    """Format 0.3 with traversals is accepted; start, route and finish are sites."""
    world = _world()
    assert world["format"] == "livingproof-world/0.3"
    assert world["id"] == "hallway-corner"
    assert world["content_version"] == "0.2.0"
    assert world["traversals"] == [FORWARD, REVERSE]
    for item in world["traversals"]:
        assert set(item) == {"name", "from", "start", "route", "finish"}

    realization.supported(world)
    assert "traversals" in world
    assert world["traversals"] == [FORWARD, REVERSE]

    model = realization.compile_model(realization.to_mjcf(world, **declared(world, WORLD_SHA256)))
    walls = [g["name"] for g in world["geometry"] if g["role"] == "wall"]
    assert walls
    for name in walls:
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) >= 0

    for name in ("spawn-west", "spawn-north", "end-north", "end-west"):
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name) >= 0
    for name in ("route-forward", "route-reverse"):
        point = next(p for p in world["places"] if p["name"] == name)["points"][0]
        assert list(model.site(f"{name}/0").pos) == pytest.approx(point)

    west = model.site("spawn-west").pos
    assert west[0] == pytest.approx(-2.5)
    assert west[1] == pytest.approx(0.0)
    assert _yaw(model, "spawn-west") == pytest.approx(0.0)

    north = model.site("spawn-north").pos
    assert north[0] == pytest.approx(0.0)
    assert north[1] == pytest.approx(2.5)
    assert _yaw(model, "spawn-north") == pytest.approx(-90.0 * math.pi / 180.0)

    end_north = model.site("end-north").pos
    assert end_north[0] == pytest.approx(0.0)
    assert end_north[1] == pytest.approx(3.0)

    end_west = model.site("end-west").pos
    assert end_west[0] == pytest.approx(-3.0)
    assert end_west[1] == pytest.approx(0.0)
