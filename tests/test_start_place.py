# SPDX-License-Identifier: Apache-2.0
"""The setup config's start place: the base begins at a named pose place of the world (#393 regression).

Since #393 removed compose.place, the base began at the world origin whatever the scenario's start
place was, so a walk of 5.5 m from spawn-entrance became a 3.0 m walk from the centre.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest
from world_fixtures import spec

from livingproof_sim import ContractValidationError
from livingproof_sim_mujoco.simulator import MujocoSimulator

HALLWAY = "hallway-open/0.2.0/world.json"
BASE = {"trial": "test-trial", "robot": "free"}
# A free-joint base like a humanoid's pelvis, with a keyframe that sets height and a joint.
FREE_XML = """\
<mujoco model="free-body">
  <worldbody>
    <body name="base" pos="0 0 0.3">
      <freejoint name="root"/>
      <geom name="base-geom" type="sphere" size="0.05" mass="1"/>
      <body name="leg" pos="0 0 -0.1">
        <joint name="hip" type="hinge" axis="0 1 0"/>
        <geom name="leg-geom" type="capsule" size="0.02 0.05" mass="0.2"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="hip-act" joint="hip" gear="1"/>
  </actuator>
  <keyframe>
    <key name="stand" qpos="0 0 0.3 1 0 0 0 0.4"/>
  </keyframe>
</mujoco>
"""
# A base on a slide joint cannot be placed in x and y by a pose.
SLIDE_XML = FREE_XML.replace(
    '<freejoint name="root"/>', '<joint name="lift" type="slide" axis="0 0 1"/>'
).replace('<key name="stand" qpos="0 0 0.3 1 0 0 0 0.4"/>', '<key name="stand" qpos="0 0.4"/>')


def _world():
    document, digest = spec(HALLWAY)
    return {"spec": document, "sha256": digest}


def _model(tmp_path: Path, xml: str = FREE_XML) -> dict:
    path = tmp_path / "robot.xml"
    path.write_text(xml)
    return {
        "format": "mjcf",
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "base_body": "base",
        "keyframe": "stand",
        "actuators": ["hip-act"],
        "sensors": [],
        "control_dt_s": 0.02,
    }


class _Robot:
    def __init__(self, model):
        self._model = model

    def model(self):
        return self

    def to_config(self):
        return dict(self._model)

    def control(self, sensors, command):
        return {}


def _first(tmp_path, **config):
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world(), "robot_model": _model(tmp_path), **config})
    return sim.run_with_robot({"steps": 2}, _Robot(_model(tmp_path)))[0].values


def test_the_base_starts_at_the_named_place_and_keeps_the_keyframe(tmp_path):
    values = _first(tmp_path, start="spawn-entrance")
    x, y, z = values["base_pose"]["position"]
    assert (x, y) == pytest.approx((-2.5, 0.0))
    assert z == pytest.approx(0.3)  # the keyframe's height, not the place's z of 0
    assert values["joints"]["hip"]["position"] == pytest.approx(0.4)


def test_the_place_yaw_turns_the_base(tmp_path):
    values = _first(tmp_path, start="spawn-exit")
    assert values["base_pose"]["position"][:2] == pytest.approx([2.5, 0.0])
    quaternion = values["base_pose"]["quaternion"]
    yaw = 2 * math.atan2(quaternion[3], quaternion[0])
    assert abs(abs(math.degrees(yaw)) - 180.0) < 1e-6


def test_without_a_start_the_base_begins_where_the_model_puts_it(tmp_path):
    values = _first(tmp_path)
    assert values["base_pose"]["position"] == pytest.approx([0.0, 0.0, 0.3])


def test_every_run_starts_at_the_place(tmp_path):
    sim = MujocoSimulator()
    sim.setup(
        {**BASE, "world": _world(), "robot_model": _model(tmp_path), "start": "spawn-entrance"}
    )
    robot = _Robot(_model(tmp_path))
    first = sim.run_with_robot({"steps": 25}, robot)
    second = sim.run_with_robot({"steps": 1}, robot)
    assert second[0].values["base_pose"]["position"][:2] == pytest.approx([-2.5, 0.0])
    assert first[0].values["base_pose"] == second[0].values["base_pose"]


def test_a_robots_own_model_is_placed_when_setup_has_none(tmp_path):
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world(), "start": "spawn-centre"})
    shifted = sim.run_with_robot({"steps": 1}, _Robot(_model(tmp_path)))
    assert shifted[0].values["base_pose"]["position"][:2] == pytest.approx([0.0, 0.0])
    sim.setup({**BASE, "world": _world(), "start": "spawn-exit"})
    moved = sim.run_with_robot({"steps": 1}, _Robot(_model(tmp_path)))
    assert moved[0].values["base_pose"]["position"][:2] == pytest.approx([2.5, 0.0])


def test_the_probe_slides_to_the_place_without_a_robot():
    sim = MujocoSimulator()
    sim.setup({"trial": "t", "robot": None, "world": _world(), "start": "spawn-entrance"})
    observations = sim.run({"steps": 1})
    assert observations[0].values["base_pose"]["position"][:2] == pytest.approx([-2.5, 0.0])


@pytest.mark.parametrize("start", ["nowhere", "exit", "passage-centreline"])
def test_a_start_that_is_not_a_pose_place_is_refused_by_key(tmp_path, start):
    sim = MujocoSimulator()
    with pytest.raises(ContractValidationError) as raised:
        sim.setup({**BASE, "world": _world(), "robot_model": _model(tmp_path), "start": start})
    assert raised.value.key == "start"


def test_a_base_with_no_free_joint_is_refused_by_key_at_setup_and_at_run(tmp_path):
    slide = _model(tmp_path, SLIDE_XML)
    sim = MujocoSimulator()
    with pytest.raises(ContractValidationError) as raised:
        sim.setup({**BASE, "world": _world(), "robot_model": slide, "start": "spawn-entrance"})
    assert raised.value.key == "start"
    sim.setup({**BASE, "world": _world(), "start": "spawn-entrance"})
    with pytest.raises(ContractValidationError) as raised:
        sim.run_with_robot({"steps": 1}, _Robot(slide))
    assert raised.value.key == "start"
