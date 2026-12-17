# SPDX-License-Identifier: Apache-2.0
"""MujocoSimulator against the livingproof-sim contract.

livingproof-sim ships the contract, not a conformance suite (its tests are not
in the wheel). These tests cover each contract method, the registered name, and
the observation and stop rules the contract documents.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess

import pytest
import yaml
from world_fixtures import spec

from livingproof_sim import (
    ContractValidationError,
    ControlledSimulator,
    RunOutcome,
    Simulator,
    EndRequest,
    EndTrial,
    classify_run,
)
from livingproof_sim.contract import DEFAULT_LOOP_STEPS
from livingproof_sim_mujoco import realization
from livingproof_sim_mujoco.simulator import MujocoSimulator

ROOT = Path(__file__).resolve().parents[1]
OPEN = "hallway-open/0.1.0/world.json"
# Slide along z so a motor target is visible, and a gyro so a named sensor is returned.
# The keyframe is in the file; setup applies it only when robot_model asks.
ROBOT_XML = """\
<mujoco model="test-body">
  <worldbody>
    <body name="base" pos="-1.5 0.25 0.2">
      <joint name="lift" type="slide" axis="0 0 1"/>
      <geom name="base-geom" type="sphere" size="0.05" mass="1"/>
      <site name="imu"/>
    </body>
  </worldbody>
  <sensor>
    <gyro name="imu-gyro" site="imu"/>
  </sensor>
  <actuator>
    <motor name="lift-act" joint="lift" gear="1"/>
  </actuator>
  <keyframe>
    <key name="stand" qpos="0.5"/>
  </keyframe>
</mujoco>
"""
VALUE_KEYS = {"sensors", "joints", "base_pose", "contacts"}
FORBIDDEN_KEY_TERMS = (
    "hallway",
    "exit",
    "route",
    "intrusion",
    "grade",
    "threshold",
    "scenario",
    "verdict",
    "pass",
    "fail",
    "wall",
)


# livingproof-sim's setup schema requires trial, world and robot (#30).
BASE = {"trial": "test-trial", "robot": None}


def _world():
    document, digest = spec(OPEN)
    return {"spec": document, "sha256": digest}


def _file(tmp_path: Path) -> Path:
    path = tmp_path / "robot.xml"
    path.write_text(ROBOT_XML)
    return path


def _model(path: Path, **overrides) -> dict:
    model = {
        "format": "mjcf",
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "base_body": "base",
        "keyframe": None,
        "actuators": ["lift-act"],
        "sensors": ["imu-gyro"],
        "control_dt_s": 0.02,
    }
    model.update(overrides)
    return model


def _dump(observations) -> str:
    payload = [
        {"step": item.step, "time_s": item.time_s, "values": item.values} for item in observations
    ]
    return json.dumps(payload, sort_keys=True)


def _keys(value, found: list[str]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            found.append(str(key))
            _keys(item, found)
    elif isinstance(value, list):
        for item in value:
            _keys(item, found)


class _Robot:
    def __init__(self, model, targets=None):
        self._model = model
        self._targets = targets if targets is not None else [{}]
        self.calls = []

    def model(self):
        return self

    def to_config(self):
        return dict(self._model)

    def control(self, sensors, command):
        self.calls.append((sensors, command))
        index = min(len(self.calls) - 1, len(self._targets) - 1)
        return dict(self._targets[index])


def test_methods_satisfy_the_contract_protocols():
    sim = MujocoSimulator()
    assert isinstance(sim, Simulator)
    assert isinstance(sim, ControlledSimulator)


def test_contract_tests_are_in_the_ci_task():
    tasks = yaml.safe_load((ROOT / "Taskfile.runtime.yml").read_text())["tasks"]
    commands = [item for item in tasks["test"]["cmds"] if isinstance(item, str)]
    assert any("tests/test_simulator.py" in command.split() for command in commands)


def test_unsupported_spec_is_refused_and_not_substituted():
    world = _world()
    world["spec"] = copy.deepcopy(world["spec"])
    world["spec"]["id"] = "hallway-other"
    sim = MujocoSimulator()
    with pytest.raises(realization.Unsupported, match="hallway-other"):
        sim.setup({**BASE, "world": world})
    with pytest.raises(RuntimeError, match="setup"):
        sim.run({})


def test_id_and_version_alone_are_refused():
    sim = MujocoSimulator()
    with pytest.raises(ValueError, match="does not fetch or substitute"):
        sim.setup({**BASE, "world": {"id": "hallway-open", "version": "0.1.0"}})
    document, _digest = spec(OPEN)
    with pytest.raises(ContractValidationError) as raised:
        sim.setup({**BASE, "world": document})
    assert raised.value.key.startswith("world.")
    assert raised.value.unknown is True


def test_named_identity_must_match_the_spec():
    world = _world()
    world["id"] = "hallway-corner"
    world["version"] = "0.1.0"
    with pytest.raises(realization.Mismatch, match="MISMATCH"):
        MujocoSimulator().setup({**BASE, "world": world})


def test_run_without_a_robot_drops_the_probe_for_the_default_period_count():
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world()})
    observations = sim.run({})
    assert len(observations) == DEFAULT_LOOP_STEPS + 1
    assert [item.step for item in observations] == list(range(DEFAULT_LOOP_STEPS + 1))
    assert observations[0].time_s == 0.0
    assert observations[1].time_s == 0.02
    start = observations[0].values["base_pose"]["position"][2]
    end = observations[-1].values["base_pose"]["position"][2]
    assert start == pytest.approx(0.75)
    assert end < start
    assert observations[0].values["sensors"] == {}
    assert observations[0].values["joints"] == {}


def test_probe_contacts_the_floor_without_ending_early():
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world()})
    observations = sim.run({"steps": 25})
    assert len(observations) == 26
    contacts = [item for obs in observations for item in obs.values["contacts"]]
    assert any("floor" in (item["geom_a"], item["geom_b"]) for item in contacts)
    assert all(set(item) == {"geom_a", "geom_b", "depth"} for item in contacts)
    assert all(
        item["depth"] >= 0 for item in contacts if "floor" in (item["geom_a"], item["geom_b"])
    )


def test_same_spec_twice_is_byte_identical():
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world()})
    first = _dump(sim.run({"steps": 25}))
    second = _dump(sim.run({"steps": 25}))
    other = MujocoSimulator()
    other.setup({**BASE, "world": _world()})
    third = _dump(other.run({"steps": 25}))
    assert first == second == third


def test_observation_keys_have_no_scenario_terms():
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world()})
    observations = sim.run({"steps": 25})
    keys: list[str] = []
    for item in observations:
        _keys({"step": item.step, "time_s": item.time_s, "values": item.values}, keys)
    lowered = [key.lower() for key in keys]
    found = [key for key in lowered if any(term in key for term in FORBIDDEN_KEY_TERMS)]
    assert found == []
    assert all(set(item.values) == VALUE_KEYS for item in observations)


def test_robot_sha256_must_match_the_file(tmp_path):
    path = _file(tmp_path)
    model = _model(path, sha256="0" * 64)
    with pytest.raises(ValueError, match="sha256"):
        MujocoSimulator().setup({**BASE, "world": _world(), "robot_model": model})


def test_mjb_format_is_refused(tmp_path):
    path = _file(tmp_path)
    model = _model(path, format="mjb")
    with pytest.raises(ValueError, match="mjcf"):
        MujocoSimulator().setup({**BASE, "world": _world(), "robot_model": model})


def test_bad_control_dt_does_not_leave_the_simulator_ready(tmp_path):
    path = _file(tmp_path)
    sim = MujocoSimulator()
    with pytest.raises(ValueError, match="control_dt_s"):
        sim.setup({**BASE, "world": _world(), "robot_model": _model(path, control_dt_s=True)})
    with pytest.raises(ValueError, match="control_dt_s"):
        sim.setup({**BASE, "world": _world(), "robot_model": _model(path, control_dt_s=0)})
    with pytest.raises(RuntimeError, match="setup"):
        sim.run({})
    with pytest.raises(ValueError, match="multiple"):
        sim.setup({**BASE, "world": _world(), "robot_model": _model(path, control_dt_s=0.025)})


def test_non_mapping_robot_model_is_rejected():
    with pytest.raises(ContractValidationError) as raised:
        MujocoSimulator().setup({**BASE, "world": _world(), "robot_model": ["not", "a", "mapping"]})
    assert raised.value.key == "robot_model"


def test_an_unknown_setup_key_is_refused_before_anything_is_built():
    sim = MujocoSimulator()
    with pytest.raises(ContractValidationError) as raised:
        sim.setup({**BASE, "world": _world(), "colour": "red"})
    assert raised.value.key == "colour"
    assert raised.value.unknown is True
    with pytest.raises(RuntimeError, match="setup"):
        sim.run({})


@pytest.mark.parametrize("missing", ["trial", "world", "robot"])
def test_setup_requires_trial_world_and_robot(missing):
    config = {**BASE, "world": _world()}
    del config[missing]
    with pytest.raises(ContractValidationError) as raised:
        MujocoSimulator().setup(config)
    assert raised.value.key == missing


@pytest.mark.parametrize("missing", ["keyframe", "actuators", "sensors", "control_dt_s", "format"])
def test_a_partial_robot_model_is_refused(tmp_path, missing):
    model = _model(_file(tmp_path))
    del model[missing]
    sim = MujocoSimulator()
    with pytest.raises(ContractValidationError) as raised:
        sim.setup({**BASE, "world": _world(), "robot_model": model})
    assert raised.value.key == f"robot_model.{missing}"
    with pytest.raises(RuntimeError, match="setup"):
        sim.run({})


def test_an_unknown_robot_model_key_is_refused(tmp_path):
    model = _model(_file(tmp_path), colour="red")
    with pytest.raises(ContractValidationError) as raised:
        MujocoSimulator().setup({**BASE, "world": _world(), "robot_model": model})
    assert raised.value.key == "robot_model.colour"
    assert raised.value.unknown is True


def test_an_unknown_trial_key_is_refused_before_a_step_or_control_call(tmp_path):
    path = _file(tmp_path)
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world(), "robot_model": _model(path)})
    with pytest.raises(ContractValidationError) as raised:
        sim.run({"stepz": 3})
    assert (raised.value.key, raised.value.unknown) == ("stepz", True)
    robot = _Robot(_model(path))
    with pytest.raises(ContractValidationError) as raised:
        sim.run_with_robot({"steps": 1, "cmd": {}}, robot)
    assert (raised.value.key, raised.value.unknown) == ("cmd", True)
    assert robot.calls == []


def test_attaching_a_robot_does_not_surface_the_empty_prefix_notice(tmp_path):
    import warnings

    path = _file(tmp_path)
    sim = MujocoSimulator()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        sim.setup({**BASE, "world": _world(), "robot_model": _model(path)})


def test_generic_robot_model_sensors_and_targets(tmp_path):
    """The caller supplies the model. Sensors come back, and targets come from the robot.

    This is the replacement for the removed composition adapter. The robot is the
    test body in this file. Nothing here imports a robot maker.
    """
    path = _file(tmp_path)
    described = _model(path)
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world(), "robot_model": described})
    robot = _Robot(described, targets=[{"lift-act": 40.0}])
    observations = sim.run_with_robot({"steps": 5, "command": {"velocity": [0.5]}}, robot)
    assert observations[0].values["base_pose"]["position"] == pytest.approx([-1.5, 0.25, 0.2])
    assert observations[0].values["sensors"]["imu-gyro"] == pytest.approx([0.0, 0.0, 0.0])
    assert robot.calls[0][0]["sensors"]["imu-gyro"] == pytest.approx([0.0, 0.0, 0.0])
    assert robot.calls[0][1] == {"velocity": [0.5]}
    assert (
        observations[-1].values["base_pose"]["position"][2]
        > observations[0].values["base_pose"]["position"][2]
    )


def test_hallway_open_with_a_test_model(tmp_path):
    path = _file(tmp_path)
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world(), "robot_model": _model(path)})
    robot = _Robot(_model(path))
    observations = sim.run_with_robot({"steps": 2, "command": {"velocity": [0.5]}}, robot)
    assert [item.time_s for item in observations] == [0.0, 0.02, 0.04]
    assert len(robot.calls) == 2
    assert robot.calls[0][0] == observations[0].values
    assert robot.calls[0][1] == {"velocity": [0.5]}
    pose = observations[0].values["base_pose"]
    assert pose["position"] == pytest.approx([-1.5, 0.25, 0.2])
    assert pose["quaternion"] == pytest.approx([1.0, 0.0, 0.0, 0.0])
    assert observations[0].values["sensors"]["imu-gyro"] == pytest.approx([0.0, 0.0, 0.0])
    assert observations[0].values["joints"]["lift"]["position"] == pytest.approx(0.0)
    assert set(observations[0].values) == VALUE_KEYS


def test_control_is_called_once_per_period_and_cannot_mutate_sensors(tmp_path):
    path = _file(tmp_path)
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world(), "robot_model": _model(path)})

    class _Mutating(_Robot):
        def __init__(self, model):
            super().__init__(model, targets=[{}, {}])
            self.received = []

        def control(self, sensors, command):
            self.received.append(copy.deepcopy(command))
            sensors["base_pose"]["position"][2] = 99.0
            command["velocity"].append(9)
            return super().control(sensors, command)

    robot = _Mutating(_model(path))
    observations = sim.run_with_robot({"steps": 2, "command": {"velocity": [0.5]}}, robot)
    assert len(robot.calls) == 2
    assert observations[0].values["base_pose"]["position"][2] == pytest.approx(0.2)
    assert robot.received == [{"velocity": [0.5]}, {"velocity": [0.5]}]


def test_targets_apply_on_the_next_period(tmp_path):
    path = _file(tmp_path)
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world(), "robot_model": _model(path)})
    robot = _Robot(_model(path), targets=[{"lift-act": 40.0}])
    observations = sim.run_with_robot({"steps": 5}, robot)
    assert (
        observations[-1].values["base_pose"]["position"][2]
        > observations[0].values["base_pose"]["position"][2]
    )


def test_empty_targets_keep_the_previous_targets(tmp_path):
    path = _file(tmp_path)
    model = _model(path)

    def _height(targets):
        sim = MujocoSimulator()
        sim.setup({**BASE, "world": _world(), "robot_model": model})
        observations = sim.run_with_robot({"steps": 2}, _Robot(model, targets=targets))
        return observations[-1].values["base_pose"]["position"][2]

    held = _height([{"lift-act": 40.0}, {}])
    forced = _height([{"lift-act": 40.0}, {"lift-act": 40.0}])
    cleared = _height([{"lift-act": 40.0}, {"lift-act": 0.0}])
    assert held == forced
    assert held > cleared


def test_keyframe_sets_the_initial_pose(tmp_path):
    path = _file(tmp_path)
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world(), "robot_model": _model(path, keyframe="stand")})
    posed = sim.run_with_robot({"steps": 0}, _Robot(_model(path)))
    assert posed[0].values["base_pose"]["position"] == pytest.approx([-1.5, 0.25, 0.7])
    plain = MujocoSimulator()
    plain.setup({**BASE, "world": _world(), "robot_model": _model(path)})
    resting = plain.run_with_robot({"steps": 0}, _Robot(_model(path)))
    assert resting[0].values["base_pose"]["position"] == pytest.approx([-1.5, 0.25, 0.2])


def test_setup_robot_model_wins_over_the_robots_own_model(tmp_path):
    path = _file(tmp_path)
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world(), "robot_model": _model(path, control_dt_s=0.02)})

    class _Different(_Robot):
        def model(self):
            raise AssertionError("setup robot_model should be used")

    observations = sim.run_with_robot({"steps": 1}, _Different(_model(path, control_dt_s=0.04)))
    assert [item.time_s for item in observations] == [0.0, 0.02]


def test_run_with_robot_uses_the_robots_model_when_setup_omits_it(tmp_path):
    path = _file(tmp_path)
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world()})
    robot = _Robot(_model(path, control_dt_s=0.04))
    observations = sim.run_with_robot({"steps": 1}, robot)
    assert observations[0].values["base_pose"]["position"] == pytest.approx([-1.5, 0.25, 0.2])
    assert [item.time_s for item in observations] == [0.0, 0.04]
    assert len(robot.calls) == 1


@pytest.mark.parametrize(
    ("change", "key", "unknown"),
    [("drop-keyframe", "robot_model.keyframe", False), ("add-colour", "robot_model.colour", True)],
)
def test_the_robots_own_model_is_checked_like_setups_robot_model(tmp_path, change, key, unknown):
    # Vera's N1 on #399: with no setup robot_model, robot.model().to_config() was spawned
    # without livingproof-sim's robot model schema check.
    model = _model(_file(tmp_path))
    if change == "drop-keyframe":
        del model["keyframe"]
    else:
        model["colour"] = "red"
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world()})
    probe = _dump(sim.run({"steps": 2}))
    robot = _Robot(model)
    with pytest.raises(ContractValidationError) as raised:
        sim.run_with_robot({"steps": 1}, robot)
    assert raised.value.key == key
    assert raised.value.unknown is unknown
    assert robot.calls == []
    # Nothing was spawned: the probe world from setup is still the one that runs.
    assert _dump(sim.run({"steps": 2})) == probe


def test_a_setup_refused_by_a_later_package_check_leaves_the_earlier_setup(tmp_path):
    # Vera's N3 on #399: a config that passes validate_setup but fails this package's own
    # checks (an actuator the MJCF lacks) used to replace the stored world anyway.
    path = _file(tmp_path)
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world()})
    world_before = copy.deepcopy(sim._world)
    model_before = sim._model
    geoms_before = sim._model.ngeom
    probe = _dump(sim.run({"steps": 2}))
    document, digest = spec("hallway-corner/0.2.0/world.json")
    other_world = {"spec": document, "sha256": digest}
    with pytest.raises(ValueError, match="actuator") as raised:
        sim.setup(
            {**BASE, "world": other_world, "robot_model": _model(path, actuators=["wing-act"])}
        )
    assert not isinstance(raised.value, ContractValidationError)
    assert sim._world == world_before
    assert sim._model is model_before
    assert sim._model.ngeom == geoms_before
    assert sim._robot_model is None
    assert _dump(sim.run({"steps": 2})) == probe
    # A later install from the stored world (the robot's own model) builds the earlier world.
    # The test robot sees the same observations in both hallways (Vera's N1 on #400), so the
    # geom count is what tells them apart: hallway-corner has more geoms than hallway-open.
    fresh = MujocoSimulator()
    fresh.setup({**BASE, "world": _world()})
    expected = _dump(fresh.run_with_robot({"steps": 2}, _Robot(_model(path))))
    assert _dump(sim.run_with_robot({"steps": 2}, _Robot(_model(path)))) == expected
    assert sim._model.ngeom == fresh._model.ngeom


# A second body with other names: a push along x, an accelerometer and two geoms.
OTHER_ROBOT_XML = """\
<mujoco model="other-body">
  <worldbody>
    <body name="cart" pos="-1.5 0.25 0.2">
      <joint name="push" type="slide" axis="1 0 0"/>
      <geom name="cart-geom" type="box" size="0.05 0.05 0.05" mass="1"/>
      <geom name="cart-mast" type="capsule" fromto="0 0 0 0 0 0.1" size="0.01" mass="0.1"/>
      <site name="imu"/>
    </body>
  </worldbody>
  <sensor>
    <accelerometer name="imu-acc" site="imu"/>
  </sensor>
  <actuator>
    <motor name="push-act" joint="push" gear="1"/>
  </actuator>
</mujoco>
"""


def _other_model(tmp_path: Path) -> dict:
    path = tmp_path / "other.xml"
    path.write_text(OTHER_ROBOT_XML)
    return _model(path, base_body="cart", actuators=["push-act"], sensors=["imu-acc"])


def test_a_later_run_with_a_different_robot_uses_that_robots_model(tmp_path):
    first = _model(_file(tmp_path))
    second = _other_model(tmp_path)
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world()})
    before = sim.run_with_robot({"steps": 1}, _Robot(first, targets=[{"lift-act": 1.0}]))
    assert set(before[-1].values["sensors"]) == {"imu-gyro"}

    observations = sim.run_with_robot({"steps": 2}, _Robot(second, targets=[{"push-act": 5.0}]))
    assert set(observations[-1].values["sensors"]) == {"imu-acc"}
    assert observations[-1].values["base_pose"]["position"][0] > -1.5
    actuators = [sim._model.actuator(index).name for index in range(sim._model.nu)]
    assert actuators == ["push-act"]
    assert {"cart-geom", "cart-mast"} <= {sim._model.geom(i).name for i in range(sim._model.ngeom)}

    # And back again: the first robot's model is installed once more.
    again = sim.run_with_robot({"steps": 1}, _Robot(first))
    assert set(again[-1].values["sensors"]) == {"imu-gyro"}


def test_a_later_robots_own_model_is_checked(tmp_path):
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world()})
    sim.run_with_robot({"steps": 1}, _Robot(_model(_file(tmp_path))))
    bad = {**_other_model(tmp_path), "sha256": "0" * 64}
    robot = _Robot(bad)
    with pytest.raises(ValueError):
        sim.run_with_robot({"steps": 1}, robot)
    assert robot.calls == []


def test_the_same_robots_model_is_not_rebuilt_on_each_run(tmp_path):
    model = _model(_file(tmp_path))
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world()})
    first = sim.run_with_robot({"steps": 2}, _Robot(model))
    compiled = sim._model
    second = sim.run_with_robot({"steps": 2}, _Robot(dict(model)))
    assert sim._model is compiled
    assert _dump(first) == _dump(second)


def test_setup_robot_model_still_wins_on_a_later_run(tmp_path):
    path = _file(tmp_path)
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world(), "robot_model": _model(path)})
    sim.run_with_robot({"steps": 1}, _Robot(_model(path)))
    observations = sim.run_with_robot({"steps": 1}, _Robot(_other_model(tmp_path)))
    assert set(observations[-1].values["sensors"]) == {"imu-gyro"}


def test_an_end_returns_the_observations_up_to_the_ending_call(tmp_path):
    path = _file(tmp_path)
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world(), "robot_model": _model(path)})
    request = EndRequest("left-world", tick=2)

    class _Ending(_Robot):
        def control(self, sensors, command):
            self.calls.append((sensors, command))
            if len(self.calls) == 2:
                raise EndTrial(request)
            return {}

    robot = _Ending(_model(path))
    observations = sim.run_with_robot({"steps": 5}, robot)
    assert len(robot.calls) == 2
    assert [o.step for o in observations] == [0, 1]
    assert observations[-1].values == robot.calls[-1][0]
    result = classify_run(
        planned_steps=5, control_calls=2, ended=request, observations=len(observations)
    )
    assert result.outcome is RunOutcome.ENDED_EARLY


def test_contact_does_not_end_the_trial(tmp_path):
    path = _file(tmp_path)
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world(), "robot_model": _model(path)})
    robot = _Robot(_model(path), targets=[{}])
    steps = 20
    observations = sim.run_with_robot({"steps": steps}, robot)
    assert len(robot.calls) == steps
    contacts = [item for obs in observations for item in obs.values["contacts"]]
    assert any("floor" in (item["geom_a"], item["geom_b"]) for item in contacts)
    result = classify_run(planned_steps=steps, control_calls=steps, raised=None)
    assert result.outcome is RunOutcome.COMPLETED


def test_unknown_and_non_numeric_targets_are_refused(tmp_path):
    path = _file(tmp_path)
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world(), "robot_model": _model(path)})

    class _Bad(_Robot):
        def __init__(self, model, returned):
            super().__init__(model)
            self._returned = returned

        def control(self, sensors, command):
            return self._returned

    with pytest.raises(ContractValidationError) as raised:
        sim.run_with_robot({"steps": 1}, _Bad(_model(path), {"no-such": 1.0}))
    assert (raised.value.key, raised.value.unknown) == ("no-such", True)
    with pytest.raises(ContractValidationError) as raised:
        sim.run_with_robot({"steps": 1}, _Bad(_model(path), {"lift-act": "1"}))
    assert (raised.value.key, raised.value.unknown) == ("lift-act", False)


@pytest.mark.parametrize(
    "bad",
    [float("nan"), float("inf"), float("-inf"), 10**400],
    ids=["nan", "inf", "-inf", "10**400"],
)
def test_non_finite_targets_are_refused(tmp_path, bad):
    path = _file(tmp_path)
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world(), "robot_model": _model(path)})

    class _Fixed(_Robot):
        def control(self, sensors, command):
            self.calls.append((sensors, command))
            return {"lift-act": bad}

    with pytest.raises(ContractValidationError) as caught:
        sim.run_with_robot({"steps": 1}, _Fixed(_model(path)))
    assert caught.value.key == "lift-act"
    assert not isinstance(caught.value, EndTrial)


def test_an_unstable_target_is_an_execution_error(tmp_path):
    path = _file(tmp_path)
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world(), "robot_model": _model(path)})
    robot = _Robot(_model(path), targets=[{"lift-act": 9e9}])
    with pytest.raises(RuntimeError, match="control period") as caught:
        sim.run_with_robot({"steps": 200}, robot)
    assert not isinstance(caught.value, EndTrial)
    message = str(caught.value)
    assert any(name in message for name in ("BADQPOS", "BADQVEL", "BADQACC", "non-finite"))
    assert " at time " in message
    result = classify_run(
        planned_steps=200,
        control_calls=len(robot.calls),
        raised=caught.value,
    )
    assert result.outcome is RunOutcome.EXECUTION_ERROR
    assert len(robot.calls) < 200


def test_a_non_finite_state_is_instability_without_a_new_warning():
    from livingproof_sim_mujoco.simulator import _instability, _warning_counts

    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world()})
    sim._data.qvel[0] = float("nan")
    detail = _instability(sim._data, _warning_counts(sim._data))
    assert detail is not None
    assert "non-finite qvel" in detail


def test_returned_run_time_never_decreases(tmp_path):
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world()})
    _assert_time_does_not_decrease(sim.run({"steps": 25}))
    path = _file(tmp_path)
    model = _model(path)
    armed = MujocoSimulator()
    armed.setup({**BASE, "world": _world(), "robot_model": model})
    _assert_time_does_not_decrease(
        armed.run_with_robot({"steps": 10}, _Robot(model, targets=[{"lift-act": 1.0}]))
    )


def _assert_time_does_not_decrease(observations):
    times = [item.time_s for item in observations]
    assert all(later >= earlier for earlier, later in zip(times, times[1:]))


def test_release_manual_does_not_offer_a_debian_12_install():
    text = (ROOT / "docs" / "release.md").read_text()
    assert "apt install" not in text
    assert "A Debian 12 amd64 package is optional" not in text
    assert "task smoke:debian" in text


def test_bad_steps_and_command_are_rejected(tmp_path):
    path = _file(tmp_path)
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world(), "robot_model": _model(path)})
    robot = _Robot(_model(path))
    with pytest.raises(ContractValidationError) as raised:
        sim.run_with_robot({"steps": -1}, robot)
    assert raised.value.key == "steps"
    with pytest.raises(ContractValidationError) as raised:
        sim.run_with_robot({"steps": 1, "command": [1]}, robot)
    assert raised.value.key == "command"
    assert robot.calls == []


def test_stop_is_idempotent_and_run_requires_setup(tmp_path):
    sim = MujocoSimulator()
    with pytest.raises(RuntimeError, match="before run"):
        sim.run({})
    with pytest.raises(RuntimeError, match="before run_with_robot"):
        sim.run_with_robot({}, _Robot({}))
    sim.setup({**BASE, "world": _world()})
    sim.stop()
    sim.stop()
    with pytest.raises(RuntimeError, match="before run"):
        sim.run({})
    path = _file(tmp_path)
    sim.setup({**BASE, "world": _world(), "robot_model": _model(path)})
    sim.stop()
    with pytest.raises(RuntimeError, match="before run_with_robot"):
        sim.run_with_robot({"steps": 1}, _Robot(_model(path)))


def test_a_robot_without_control_is_rejected(tmp_path):
    path = _file(tmp_path)
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world(), "robot_model": _model(path)})

    class _ModelOnly:
        def model(self):
            return self

    with pytest.raises(TypeError, match="control"):
        sim.run_with_robot({"steps": 1}, _ModelOnly())


def test_runtime_requires_python_3_12_for_the_contract():
    """livingproof-sim 1.5.0 does not install on Python 3.11."""
    package = (ROOT / "tools" / "package.py").read_text()
    assert "sys.version_info[:2] != (3, 12)" in package
    assert "python3 (>= 3.12), python3 (<< 3.13)" in package
    assert "python:3.12-slim-bookworm@" in (ROOT / "tools" / "smoke.sh").read_text()
    assert "MUJOCO_LOG.TXT" in (ROOT / ".gitignore").read_text()


def test_simulator_page_is_linked_from_the_manual():
    page = (ROOT / "docs" / "simulator.md").read_text()
    assert "livingproof.sims" in page
    assert "run_with_robot" in page
    assert "does not fetch or substitute" in page
    readme = (ROOT / "README.md").read_text()
    assert "docs/simulator.md" in readme
    assert "simulator.md" in (ROOT / "mkdocs.yml").read_text()
    assert "docs/simulator.md" in (ROOT / "tools" / "manual" / "mkdocs.yml").read_text()


def test_installed_wheel_resolves_mujoco_by_name(tmp_path):
    dist = tmp_path / "dist"
    subprocess.run(["uv", "build", "--wheel", "--out-dir", str(dist)], check=True, cwd=ROOT)
    wheel = next(dist.glob("*.whl"))
    env = tmp_path / "venv"
    subprocess.run(["uv", "venv", "--python", "3.12", str(env)], check=True)
    python = env / "bin" / "python"
    subprocess.run(["uv", "pip", "install", "--python", str(python), str(wheel)], check=True)
    script = tmp_path / "check.py"
    script.write_text(
        "from livingproof_sim import ControlledSimulator, describe_sim, load_sim\n"
        "sim = load_sim('mujoco')\n"
        "assert type(sim).__name__ == 'MujocoSimulator'\n"
        "assert isinstance(sim, ControlledSimulator)\n"
        "info = describe_sim('mujoco')\n"
        "assert info.name == 'mujoco'\n"
        "assert info.entry_point == 'livingproof_sim_mujoco.simulator:MujocoSimulator'\n"
        "assert info.distribution == 'livingproof-sim-mujoco'\n"
    )
    subprocess.run([str(python), str(script)], check=True)


def test_robot_geoms_with_disabled_collision_collide_with_world_without_self_collision(tmp_path):
    """Robot geoms with contype/conaffinity 0/0 register wall contact without self-collision."""
    xml = """
    <mujoco model="non-colliding-robot">
      <default>
        <geom contype="0" conaffinity="0"/>
      </default>
      <worldbody>
        <body name="base" pos="0 0 0.5">
          <geom name="torso" type="box" size="0.1 0.1 0.1" mass="1"/>
          <geom name="overlap" type="box" size="0.1 0.1 0.1" mass="0.1"/>
          <geom name="foot" type="box" size="0.05 0.05 0.05" pos="0 0 -0.1" contype="1" conaffinity="1" mass="0.5"/>
          <joint name="slide_y" type="slide" axis="0 1 0"/>
        </body>
      </worldbody>
      <actuator>
        <velocity name="drive_y" joint="slide_y" kv="50"/>
      </actuator>
    </mujoco>
    """
    path = tmp_path / "robot.xml"
    path.write_text(xml)
    model = _model(path, actuators=["drive_y"], sensors=[])
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world(), "robot_model": model})
    # Overlapping robot geoms (torso, overlap, foot) must not self-collide.
    assert sim._model.geom("torso").contype == 0
    assert sim._model.geom("torso").conaffinity == 2

    class _DriveToWall:
        def model(self):
            return None

        def control(self, obs, command):
            return {"drive_y": 2.0}

    observations = sim.run_with_robot({"steps": 50}, _DriveToWall())
    wall_contacts = [
        c
        for obs in observations
        for c in obs.values["contacts"]
        if "wall-left" in (c["geom_a"], c["geom_b"])
    ]
    assert wall_contacts, "Expected robot geom with 0/0 collision to register wall-left contact"
