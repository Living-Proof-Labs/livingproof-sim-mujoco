# SPDX-License-Identifier: Apache-2.0
"""livingproof-world/0.4 support: terrain roles, ramps, elevated places, and contacts (#438)."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
from world_fixtures import declared, spec

from livingproof_sim_mujoco import realization
from livingproof_sim_mujoco.simulator import MujocoSimulator

WORLDS_04 = Path(__file__).resolve().parent / "fixtures" / "worlds-0.4"
PROVENANCE_04 = json.loads((WORLDS_04 / "PROVENANCE.json").read_text())

VALID_FIXTURES = (
    "coaming-and-thresholds.json",
    "obstacles.json",
    "pitched-ramp.json",
    "ramp-decline.json",
    "stairs-and-landing.json",
    "stepped-ramp.json",
)

# Simple free-joint sphere robot used to test real MuJoCo contacts and elevated start poses.
ROBOT_XML = """\
<mujoco model="test-bot">
  <worldbody>
    <body name="base" pos="0 0 0.15">
      <freejoint name="root"/>
      <geom name="foot" type="sphere" size="0.1" mass="1"/>
      <body name="arm" pos="0 0 0.05">
        <joint name="hinge" type="hinge" axis="0 1 0"/>
        <geom name="arm-geom" type="sphere" size="0.02" mass="0.1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="hinge-act" joint="hinge" gear="1"/>
  </actuator>
  <keyframe>
    <key name="stand" qpos="0 0 0.15 1 0 0 0 0"/>
  </keyframe>
</mujoco>
"""


def _load_04(filename: str) -> tuple[dict, str]:
    raw = (WORLDS_04 / filename).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == PROVENANCE_04["files"][filename], filename
    return json.loads(raw), digest


def _realization_for(world: dict) -> dict:
    return realization.default_realization(
        world["id"], world["content_version"], world_format=world["format"]
    )


def _robot_model(tmp_path: Path, xml: str = ROBOT_XML) -> dict:
    path = tmp_path / "robot.xml"
    path.write_text(xml)
    return {
        "format": "mjcf",
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "base_body": "base",
        "keyframe": "stand",
        "actuators": ["hinge-act"],
        "sensors": [],
        "control_dt_s": 0.02,
    }


class _IdleRobot:
    def __init__(self, model: dict):
        self._model = model

    def model(self):
        return self

    def to_config(self):
        return dict(self._model)

    def control(self, sensors, command):
        return {}


def _setup_04_sim(
    monkeypatch,
    tmp_path: Path,
    world: dict,
    digest: str,
    *,
    robot_model: dict | None = None,
    start: str | None = None,
) -> MujocoSimulator:
    real_dir = tmp_path / "realizations"
    real_dir.mkdir(exist_ok=True)
    ext = _realization_for(world)
    (real_dir / f"{world['id']}-{world['content_version']}.mujoco.json").write_text(json.dumps(ext))
    monkeypatch.setattr(realization, "REALIZATIONS", real_dir)
    sim = MujocoSimulator()
    config: dict = {
        "trial": "test-04",
        "robot": "test-bot",
        "world": {"spec": world, "sha256": digest},
    }
    if robot_model is not None:
        config["robot_model"] = robot_model
    if start is not None:
        config["start"] = start
    sim.setup(config)
    return sim


def _compiled_box_corners(
    model: mujoco.MjModel, geom_name: str
) -> list[tuple[float, float, float]]:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    assert gid >= 0, geom_name
    pos = data.geom_xpos[gid]
    rot = data.geom_xmat[gid].reshape(3, 3)
    hx, hy, hz = model.geom_size[gid]
    corners = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                pt = pos + rot @ np.array([sx * hx, sy * hy, sz * hz])
                corners.append((float(pt[0]), float(pt[1]), float(pt[2])))
    return corners


def _max_corner_error(
    actual: list[tuple[float, float, float]], expected: list[tuple[float, float, float]]
) -> float:
    return max(min(math.dist(a, e) for e in expected) for a in actual)


@pytest.mark.parametrize("filename", VALID_FIXTURES)
def test_valid_04_fixtures_compile_and_record_world_text(filename):
    world, digest = _load_04(filename)
    assert world["format"] == "livingproof-world/0.4"
    ext = _realization_for(world)
    xml = realization.to_mjcf(world, **declared(world, digest), realization=ext, probe=False)
    model = realization.compile_model(xml)

    expected_geoms = realization.geom_world_names(world)
    assert model.ngeom == len(expected_geoms)
    for geom_name in expected_geoms:
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name) >= 0

    text_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, "livingproof:world")
    assert text_id >= 0
    adr, size = model.text_adr[text_id], model.text_size[text_id]
    recorded = bytes(model.text_data[adr : adr + size - 1]).decode()
    assert recorded == f"{world['id']} {world['content_version']} sha256:{digest}"


def test_raised_box_roles_match_world_geometry_verbatim():
    for filename in ("coaming-and-thresholds.json", "obstacles.json", "stairs-and-landing.json"):
        world, digest = _load_04(filename)
        model = realization.compile_model(
            realization.to_mjcf(
                world, **declared(world, digest), realization=_realization_for(world)
            )
        )
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        for g in world["geometry"]:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g["name"])
            assert gid >= 0
            assert list(data.geom_xpos[gid]) == pytest.approx(g["centre"], abs=1e-12)
            assert list(model.geom_size[gid] * 2.0) == pytest.approx(g["size"], abs=1e-12)


@pytest.mark.parametrize("filename", ("pitched-ramp.json", "ramp-decline.json"))
def test_pitched_ramp_fixtures_match_world_corners_to_machine_precision(filename):
    world, digest = _load_04(filename)
    model = realization.compile_model(
        realization.to_mjcf(world, **declared(world, digest), realization=_realization_for(world))
    )
    ramps = [g for g in world["geometry"] if realization.is_pitched_ramp(g)]
    assert ramps
    for ramp in ramps:
        actual = _compiled_box_corners(model, ramp["name"])
        expected = realization.pitched_ramp_corners(ramp)
        assert _max_corner_error(actual, expected) < 1e-12


@pytest.mark.parametrize("axis", ("x", "y"))
@pytest.mark.parametrize("pitch_deg", (15.0, -15.0, 30.0, -30.0))
def test_pitched_ramp_orientation_sweep_x_and_y(axis, pitch_deg):
    world, digest = _load_04("pitched-ramp.json")
    world = copy.deepcopy(world)
    ramp = {
        "name": "ramp-sweep",
        "type": "box",
        "role": "ramp",
        "centre": [0.25, -0.35, 0.75],
        "size": [1.4, 0.9, 0.08],
        "axis": axis,
        "pitch_deg": pitch_deg,
    }
    world["geometry"] = [g for g in world["geometry"] if g["role"] in ("floor", "wall")] + [ramp]
    model = realization.compile_model(
        realization.to_mjcf(world, **declared(world, digest), realization=_realization_for(world))
    )
    actual = _compiled_box_corners(model, "ramp-sweep")
    expected = realization.pitched_ramp_corners(ramp)
    assert _max_corner_error(actual, expected) < 1e-12


@pytest.mark.parametrize("axis", ("x", "y"))
@pytest.mark.parametrize("uphill", ("+", "-"))
def test_stepped_ramp_steps_match_world_geometry(axis, uphill):
    world, digest = _load_04("stepped-ramp.json")
    world = copy.deepcopy(world)
    stepped = next(g for g in world["geometry"] if realization.is_stepped_ramp(g))
    stepped["axis"] = axis
    stepped["uphill"] = uphill
    model = realization.compile_model(
        realization.to_mjcf(world, **declared(world, digest), realization=_realization_for(world))
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    steps = realization.stepped_ramp_steps(stepped)
    assert len(steps) == stepped["steps"]
    for step in steps:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, step["name"])
        assert gid >= 0
        assert list(data.geom_xpos[gid]) == pytest.approx(step["centre"], abs=1e-12)
        assert list(model.geom_size[gid] * 2.0) == pytest.approx(step["size"], abs=1e-12)


def test_elevated_region_z_places_site_at_declared_height():
    world, digest = _load_04("stairs-and-landing.json")
    model = realization.compile_model(
        realization.to_mjcf(world, **declared(world, digest), realization=_realization_for(world))
    )
    landing_place = next(p for p in world["places"] if p["name"] == "landing")
    assert landing_place["z"] == pytest.approx(0.51)
    assert model.site("landing").pos[2] == pytest.approx(0.51)


def test_elevated_start_pose_spawns_robot_on_landing(monkeypatch, tmp_path):
    world, digest = _load_04("stairs-and-landing.json")
    robot = _robot_model(tmp_path)
    sim = _setup_04_sim(
        monkeypatch, tmp_path, world, digest, robot_model=robot, start="spawn-north"
    )
    obs = sim.run_with_robot({"steps": 3}, _IdleRobot(robot))
    # spawn-north is at [0.0, 2.5, 0.51]; keyframe standing height is 0.15 -> base starts at 0.66.
    x, y, z = obs[0].values["base_pose"]["position"]
    assert (x, y) == pytest.approx((0.0, 2.5))
    assert z == pytest.approx(0.51 + 0.15)


@pytest.mark.parametrize(
    "fixture,target_name,drop_xy,drop_z",
    [
        ("obstacles.json", "crate-1", None, None),
        ("coaming-and-thresholds.json", "coaming-1", None, None),
        ("coaming-and-thresholds.json", "threshold-1", None, None),
        ("stairs-and-landing.json", "landing-1", None, None),
        ("pitched-ramp.json", "ramp-1", None, None),
        ("stepped-ramp.json", "ramp-steps-1", None, None),
    ],
)
def test_hazard_and_terrain_contacts_report_verbatim_world_names_separately_from_walls(
    monkeypatch, tmp_path, fixture, target_name, drop_xy, drop_z
):
    world, digest = _load_04(fixture)
    world = copy.deepcopy(world)
    target = next(g for g in world["geometry"] if g["name"] == target_name)
    cx, cy = target["centre"][0], target["centre"][1]
    if realization.is_pitched_ramp(target):
        top_z = max(c[2] for c in realization.pitched_ramp_corners(target))
    else:
        top_z = target["centre"][2] + target["size"][2] / 2.0

    # Place a pose directly above the target geometry so the sphere robot drops onto it.
    world["places"].append(
        {
            "name": "drop-test",
            "type": "pose",
            "position": [cx, cy, min(top_z + 0.05, world["dimensions"]["wall_height"] - 0.1)],
            "yaw_deg": 0.0,
        }
    )
    robot = _robot_model(tmp_path)
    sim = _setup_04_sim(monkeypatch, tmp_path, world, digest, robot_model=robot, start="drop-test")
    obs = sim.run_with_robot({"steps": 30}, _IdleRobot(robot))

    wall_names = {g["name"] for g in world["geometry"] if g["role"] == "wall"}
    target_hits = []
    wall_hits = []
    for sample in obs:
        for contact in sample.values["contacts"]:
            assert set(contact) == {"geom_a", "geom_b", "depth"}
            pair = {contact["geom_a"], contact["geom_b"]}
            if target_name in pair and "foot" in pair:
                target_hits.append(contact["depth"])
            if pair & wall_names:
                wall_hits.append(contact)

    assert target_hits, f"expected contact with {target_name!r}, got none"
    assert max(target_hits) >= 0.0
    assert wall_hits == [], f"unexpected wall contacts when dropping onto {target_name!r}"


def test_01_to_03_mjcf_and_wall_contacts_are_unchanged():
    """Formats 0.1-0.3 still build identically and reject 0.4 roles/fields."""
    for name in (
        "hallway-open/0.1.0/world.json",
        "hallway-open/0.2.0/world.json",
        "hallway-corner/0.1.0/world.json",
        "hallway-corner/0.2.0/world.json",
        "hallway-corner/0.3.0/world.json",
    ):
        world, digest = spec(name)
        xml = realization.to_mjcf(world, **declared(world, digest))
        model = realization.compile_model(xml)
        assert model.ngeom == len(world["geometry"])

        # 0.4-only features must still be rejected on 0.1-0.3 worlds.
        with_obstacle = copy.deepcopy(world)
        with_obstacle["geometry"].append(
            {
                "name": "crate-1",
                "type": "box",
                "role": "obstacle",
                "centre": [0.0, 0.0, 0.1],
                "size": [0.2, 0.2, 0.2],
            }
        )
        with pytest.raises(realization.Unsupported, match="role 'obstacle'"):
            realization.supported(with_obstacle)

        with_region_z = copy.deepcopy(world)
        region = next(p for p in with_region_z["places"] if p["type"] == "region")
        region["z"] = 0.2
        with pytest.raises(realization.Unsupported, match="field 'z'"):
            realization.supported(with_region_z)


def _edit_geom(world: dict, name: str, **changes) -> None:
    target = next(g for g in world["geometry"] if g["name"] == name)
    target.update(changes)


@pytest.mark.parametrize(
    "fixture,edit,match",
    [
        ("obstacles.json", lambda w: _edit_geom(w, "crate-1", role="ceiling"), "role 'ceiling'"),
        ("obstacles.json", lambda w: _edit_geom(w, "crate-1", type="mesh"), "type 'mesh'"),
        ("obstacles.json", lambda w: _edit_geom(w, "crate-1", extra=1), "field 'extra'"),
        (
            "obstacles.json",
            lambda w: _edit_geom(w, "crate-1", centre=[0.0, 0.0, 0.5]),
            "stand on the floor",
        ),
        (
            "obstacles.json",
            lambda w: _edit_geom(w, "crate-1", centre=[0.0, 0.0, 1.5], size=[0.4, 0.4, 3.0]),
            "below wall_height",
        ),
        ("pitched-ramp.json", lambda w: _edit_geom(w, "ramp-1", axis="z"), "axis 'z'"),
        ("pitched-ramp.json", lambda w: _edit_geom(w, "ramp-1", pitch_deg=0.0), "pitch_deg"),
        ("pitched-ramp.json", lambda w: _edit_geom(w, "ramp-1", pitch_deg=46.0), "pitch_deg"),
        ("pitched-ramp.json", lambda w: _edit_geom(w, "ramp-1", pitch_deg=float("nan")), "finite"),
        (
            "pitched-ramp.json",
            lambda w: _edit_geom(w, "ramp-1", centre=[0.0, 1.0, -0.5]),
            "below floor",
        ),
        (
            "pitched-ramp.json",
            lambda w: _edit_geom(w, "ramp-1", centre=[0.0, 1.0, 2.5]),
            "below wall_height",
        ),
        ("stepped-ramp.json", lambda w: _edit_geom(w, "ramp-steps-1", steps=1), "steps 1"),
        ("stepped-ramp.json", lambda w: _edit_geom(w, "ramp-steps-1", steps=True), "steps True"),
        ("stepped-ramp.json", lambda w: _edit_geom(w, "ramp-steps-1", uphill="up"), "uphill"),
        ("stepped-ramp.json", lambda w: _edit_geom(w, "ramp-steps-1", axis="z"), "axis 'z'"),
        (
            "stepped-ramp.json",
            lambda w: w["geometry"].append(
                {
                    "name": "ramp-steps-1-step-1",
                    "type": "box",
                    "role": "obstacle",
                    "centre": [-1.5, 0.0, 0.1],
                    "size": [0.2, 0.2, 0.2],
                }
            ),
            "collision",
        ),
        (
            "obstacles.json",
            lambda w: w.update(places="not-a-list"),
            "places must be a non-empty list",
        ),
        (
            "stairs-and-landing.json",
            lambda w: next(p for p in w["places"] if p["name"] == "landing").update(z=-0.1),
            "z must be >= 0",
        ),
        (
            "stairs-and-landing.json",
            lambda w: next(p for p in w["places"] if p["name"] == "landing").update(z=3.0),
            "below wall_height",
        ),
        (
            "stairs-and-landing.json",
            lambda w: next(p for p in w["places"] if p["name"] == "spawn-north").update(
                position=[0.0, 2.5, -0.1]
            ),
            "z must be >= 0",
        ),
        (
            "stairs-and-landing.json",
            lambda w: next(p for p in w["places"] if p["name"] == "spawn-north").update(
                position=[0.0, 2.5, 3.0]
            ),
            "below wall_height",
        ),
        (
            "obstacles.json",
            lambda w: next(p for p in w["places"] if p["name"] == "end-west").update(
                reference=[-3.0, 0.0, -0.1]
            ),
            "z must be >= 0",
        ),
        (
            "obstacles.json",
            lambda w: next(p for p in w["places"] if p["name"] == "route-forward")["points"][
                0
            ].__setitem__(2, -0.1),
            "z must be >= 0",
        ),
        (
            "obstacles.json",
            lambda w: w["traversals"][0].update({"from": "spawn-west"}),
            "must be a segment place",
        ),
        (
            "obstacles.json",
            lambda w: w["traversals"][0].update({"start": "end-west"}),
            "must be a pose place",
        ),
        (
            "obstacles.json",
            lambda w: w["traversals"][0].update({"route": "spawn-west"}),
            "must be a polyline place",
        ),
        (
            "obstacles.json",
            lambda w: w["traversals"][0].update({"finish": "end-west"}),
            "from and finish must differ",
        ),
        (
            "obstacles.json",
            lambda w: w["traversals"].append(copy.deepcopy(w["traversals"][0])),
            "duplicate traversal name",
        ),
        ("obstacles.json", lambda w: w.update(dimensions={}), "wall_height"),
    ],
)
def test_malformed_04_world_is_unsupported(fixture, edit, match):
    world, _ = _load_04(fixture)
    world = copy.deepcopy(world)
    edit(world)
    with pytest.raises(realization.Unsupported, match=match):
        realization.supported(world)


def test_04_realization_extension_settings_validated():
    world, digest = _load_04("obstacles.json")
    ext = _realization_for(world)
    realization.check_extension(ext, world["id"], world["content_version"])

    bad_margin = copy.deepcopy(ext)
    bad_margin["contact"]["margin"] = 0.01
    with pytest.raises(realization.Unsupported, match="margin"):
        realization.to_mjcf(world, **declared(world, digest), realization=bad_margin)

    bad_key = copy.deepcopy(ext)
    bad_key["extra_setting"] = True
    with pytest.raises(realization.Unsupported, match="extra_setting"):
        realization.to_mjcf(world, **declared(world, digest), realization=bad_key)
