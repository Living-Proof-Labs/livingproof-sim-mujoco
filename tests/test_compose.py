# SPDX-License-Identifier: Apache-2.0
"""The simulator, not the robot package, adds the caller's world walls and start place."""

from __future__ import annotations

import re
from pathlib import Path

import mujoco
import pytest
from world_fixtures import spec

from livingproof_sim_mujoco import compose

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "livingproof_sim_mujoco"


def test_package_does_not_read_a_robot_lock_or_scene_walls():
    """Nothing in this package reads the robot repository's lock or scene walls."""
    for path in SRC.rglob("*.py"):
        text = path.read_text()
        assert "verification.lock.json" not in text, path
        assert "scene.walls" not in text, path
        assert re.search(r"\.scene\([^)]*\)\.walls", text) is None, path


def test_missing_walls_are_incompatible():
    xml = """<mujoco><worldbody><body name="base" pos="0 0 0.3"><freejoint/>
    <geom type="sphere" size="0.1"/></body></worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    world = {
        "geometry": [
            {
                "name": "wall-left",
                "role": "wall",
                "type": "box",
                "centre": [0, 0.8, 1],
                "size": [1, 0.1, 2],
            }
        ],
        "places": [
            {"name": "spawn-entrance", "type": "pose", "position": [-2.5, 0.0, 0.0], "yaw_deg": 0}
        ],
    }
    with pytest.raises(SystemExit, match="INCOMPATIBLE") as caught:
        compose.require_composed(model, data, world, "spawn-entrance", "base")
    assert "wall-left" in str(caught.value)


def test_origin_start_is_incompatible_when_the_place_is_not():
    xml = """<mujoco><worldbody>
    <geom name="wall-left" type="box" pos="0 0.8 1" size="0.5 0.05 1"/>
    <geom name="wall-right" type="box" pos="0 -0.8 1" size="0.5 0.05 1"/>
    <body name="base" pos="0 0 0.3"><freejoint/><geom type="sphere" size="0.1"/></body>
    </worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert abs(float(data.xpos[model.body("base").id][0])) < 1e-6
    world = spec("hallway-open/0.1.0/world.json")[0]
    with pytest.raises(SystemExit, match="INCOMPATIBLE") as caught:
        compose.require_composed(model, data, world, "spawn-entrance", "base")
    assert "origin" in str(caught.value)


def test_world_with_an_unmapped_feature_is_unsupported_before_composing():
    """A spec feature MuJoCo cannot map is refused; the robot model is left as it was."""
    world = spec("hallway-open/0.1.0/world.json")[0]
    world["geometry"][1]["type"] = "mesh"
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="base"><freejoint/><geom type="sphere" size="0.1"/>'
        "</body></worldbody></mujoco>"
    )
    with pytest.raises(SystemExit, match="UNSUPPORTED: hallway-open 0.1.0: geometry 'wall-left'"):
        compose.attach_world(model, world)
    assert model.ngeom == 1


def test_compose_restores_compile_and_ignores_another_thread():
    """Composition does not leave MjSpec.compile replaced, and another thread's compile is its own."""
    import threading

    original = mujoco.MjSpec.compile
    world = spec("hallway-open/0.1.0/world.json")[0]

    class _Scene:
        def __init__(self, model):
            self.model = model

    class _Ctrl:
        def __init__(self, model):
            self.initial_qpos = model.qpos0.copy()
            self.spec = type("Spec", (), {"actuation": "pd_torque"})()

    class _Robot:
        id = "review-plain"

        def scene(self, name):
            spec = mujoco.MjSpec.from_string(
                '<mujoco><option timestep="0.002"/><worldbody><body name="base" pos="0 0 0.3">'
                '<freejoint/><geom type="sphere" size="0.1"/></body></worldbody></mujoco>'
            )
            return _Scene(spec.compile())

        def controller(self, name, scene):
            return _Ctrl(scene.model)

        def base_body(self, name):
            return "base"

        def initial_state(self, model, data, ctrl, spawn, *, start_offset=None):
            import math
            from livingproof_sim_mujoco.realization import place_pose

            del start_offset
            data.qpos[:] = ctrl.initial_qpos
            pos, yaw = place_pose(model, spawn)
            data.qpos[0], data.qpos[1] = pos[0], pos[1]
            data.qpos[3:7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
            mujoco.mj_forward(model, data)

    errors = []
    stop = threading.Event()

    def other():
        spec = mujoco.MjSpec.from_string(
            '<mujoco><option timestep="0.007"/><worldbody><body name="base" pos="0 0 0.2">'
            '<freejoint/><geom type="sphere" size="0.05"/></body></worldbody></mujoco>'
        )
        while not stop.is_set():
            model = spec.compile()
            if float(model.opt.timestep) != pytest.approx(0.007):
                errors.append(float(model.opt.timestep))
                return

    thread = threading.Thread(target=other)
    thread.start()
    try:
        model, _data, _ctrl, walls = compose.place(_Robot(), "x", world, "spawn-entrance")
    finally:
        stop.set()
        thread.join(timeout=5)
    assert mujoco.MjSpec.compile is original
    assert errors == []
    assert thread.is_alive() is False
    assert walls == ["wall-left", "wall-right"]
    assert float(model.opt.timestep) == pytest.approx(0.002)
