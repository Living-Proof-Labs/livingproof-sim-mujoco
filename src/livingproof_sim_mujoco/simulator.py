# SPDX-License-Identifier: Apache-2.0
"""MuJoCo implementation of the livingproof-sim simulator contract.

The caller passes the world spec. This module builds it through the declared
realization and spawns the caller's MJCF robot model. It does not fetch a world,
substitute a spec it cannot build, or know any robot maker.
"""

from __future__ import annotations

import copy
import hashlib
import math
import warnings
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from livingproof_sim import (
    ContractValidationError,
    EndTrial,
    validate_setup,
    validate_targets,
    validate_trial,
)
from livingproof_sim.contract import (
    DEFAULT_CONTROL_DT_S,
    DEFAULT_LOOP_STEPS,
    RobotController,
    SimulationObservation,
)
from livingproof_sim_mujoco import realization, screencast
from livingproof_sim_mujoco.realization import Mismatch

# qpos and qvel widths by MuJoCo joint type. A one-dof joint is reported as a
# number; a free or ball joint is reported as the list of its coordinates.
_JOINT_WIDTH = {
    int(mujoco.mjtJoint.mjJNT_FREE): (7, 6),
    int(mujoco.mjtJoint.mjJNT_BALL): (4, 3),
    int(mujoco.mjtJoint.mjJNT_SLIDE): (1, 1),
    int(mujoco.mjtJoint.mjJNT_HINGE): (1, 1),
}
_PROBE_BODY = "probe"
# MuJoCo resets MjData when one of these warnings increments. Continuing would
# record that reset as a normal, completed trial.
_INSTABILITY = (
    (int(mujoco.mjtWarning.mjWARN_BADQPOS), "BADQPOS"),
    (int(mujoco.mjtWarning.mjWARN_BADQVEL), "BADQVEL"),
    (int(mujoco.mjtWarning.mjWARN_BADQACC), "BADQACC"),
)


class MujocoSimulator:
    """Physics simulator registered as ``mujoco`` under ``livingproof.sims``.

    ``setup`` compiles the caller's world. With no ``robot_model`` the world
    includes the realization's probe sphere, and ``run`` steps that probe.
    ``run_with_robot`` calls ``robot.control`` once per control period. When that
    call raises ``EndTrial`` (the runner ending the trial), the loop stops, the
    screencast is finished and the observations up to the ending call are returned.
    This class never raises ``EndTrial`` and never ends a trial because of a contact,
    a place, or any other scenario condition.
    """

    def __init__(self) -> None:
        self._ready = False
        self._model: mujoco.MjModel | None = None
        self._data: mujoco.MjData | None = None
        self._world: tuple[dict[str, Any], str, str, str] | None = None
        self._robot_model: dict[str, Any] | None = None
        # True when setup's robot_model is installed. It then wins over every robot's own model.
        self._setup_has_robot_model = False
        self._base_body = _PROBE_BODY
        self._world_geoms: dict[str, str] = {}
        self._control_dt_s = DEFAULT_CONTROL_DT_S
        self._period_steps = 1
        self._actuators: dict[str, int] = {}
        self._joints: dict[str, int] = {}
        self._sensors: dict[str, int] = {}
        self._targets: dict[str, float] = {}
        self._media_dir: Path | None = None
        self._start_name: str | None = None
        # The base pose (x, y, z, yaw in degrees) of the setup config's `start` place, or None.
        self._start: tuple[float, float, float, float] | None = None

    def setup(self, config: dict[str, Any]) -> None:
        """Compile ``config['world']`` and, when given, spawn ``config['robot_model']``.

        With ``config['start']``, the name of a pose place in the world, every run starts the
        robot's base at that place's x, y and yaw and keeps its keyframe's joint pose and base
        height. A place the world lacks, or a base body the pose cannot move, raises
        ``ContractValidationError`` with ``key`` ``start``.

        With ``config['media_dir']`` each run also writes a screencast there. The config is
        first checked against livingproof-sim's setup schema (``validate_setup``), so an unknown
        key or an incomplete ``robot_model`` raises ``ContractValidationError``.
        """
        if not isinstance(config, Mapping):
            raise TypeError("setup config must be a mapping.")
        validate_setup(config)
        spec, world_id, world_version, digest = _world_request(config.get("world"))
        robot_model = _robot_model(config.get("robot_model"))
        media_dir = screencast.media_dir(config.get("media_dir"))
        # The new world is stored by _install only once every check passes, so a config this
        # package refuses (for example an actuator the MJCF lacks) leaves the earlier setup.
        start = config.get("start")
        self._install((spec, world_id, world_version, digest), robot_model, start)
        self._setup_has_robot_model = robot_model is not None
        self._media_dir = media_dir

    def run(self, trial: dict[str, Any]) -> list[SimulationObservation]:
        """Step the compiled world for ``trial['steps']`` control periods. No robot is called."""
        self._require_ready("run")
        return self._execute(trial, None)

    def run_with_robot(
        self, trial: dict[str, Any], robot: RobotController
    ) -> list[SimulationObservation]:
        """Step the world, calling ``robot.control`` once per control period.

        The setup ``robot_model`` wins on every call. When setup had none, every call
        checks the robot's own ``model().to_config()`` against the same livingproof-sim
        robot model schema as setup's ``robot_model`` (``ContractValidationError`` on a
        refusal) and spawns it before the loop unless that same model is already installed,
        so a later call with a different robot uses that robot's model. Targets apply to the
        next period. An empty mapping keeps the previous targets.
        """
        self._require_ready("run_with_robot")
        if not isinstance(robot, RobotController):
            raise TypeError("robot must have model() and control(sensors, command).")
        if not self._setup_has_robot_model:
            try:
                described = robot.model().to_config()
            except Exception as exc:
                raise TypeError(
                    "robot.model().to_config() must return the robot_model mapping."
                ) from exc
            _check_robots_own_model(described)
            own = _robot_model(described)
            # Rebuild only when this robot's checked model differs from the installed one.
            # A checked model pins the file by sha256, so equal mappings mean the same body.
            if own != self._robot_model:
                self._install(self._world, own, self._start_name)
        return self._execute(trial, robot)

    def stop(self) -> None:
        """Release the compiled model and data. A second call does nothing."""
        self._model = None
        self._data = None
        self._ready = False
        self._targets = {}
        self._actuators = {}
        self._joints = {}
        self._sensors = {}
        self._media_dir = None

    def _require_ready(self, method: str) -> None:
        if not self._ready:
            raise RuntimeError(f"Simulator.setup() must be called before {method}().")

    def _install(
        self,
        world_request: tuple[dict[str, Any], str, str, str],
        robot_model: dict[str, Any] | None,
        start: str | None = None,
    ) -> None:
        spec, world_id, world_version, digest = world_request
        xml = realization.to_mjcf(
            spec,
            world_id=world_id,
            world_version=world_version,
            sha256=digest,
            probe=robot_model is None,
        )
        world = mujoco.MjSpec.from_string(xml)
        if robot_model is not None:
            _attach_robot(world, robot_model["path"])
        model = _compile(world)
        _require_names(model, robot_model)
        actuators, joints, sensors = _indexes(model, robot_model)
        start_pose = _start_pose(spec, model, robot_model, start)
        control_dt_s = _control_dt(robot_model) if robot_model is not None else DEFAULT_CONTROL_DT_S
        period_steps = _period_steps(control_dt_s, float(model.opt.timestep))
        # Assign only after the model is complete, so a refused spec or model leaves the
        # previous setup in place, world included.
        self._world = world_request
        self._model = model
        self._data = mujoco.MjData(model)
        self._robot_model = robot_model
        self._base_body = _PROBE_BODY if robot_model is None else robot_model["base_body"]
        self._world_geoms = realization.geom_world_names(spec)
        self._start = start_pose
        self._start_name = start
        self._control_dt_s = control_dt_s
        self._period_steps = period_steps
        self._actuators = actuators
        self._joints = joints
        self._sensors = sensors
        self._targets = {}
        self._ready = True

    def _execute(
        self, trial: Mapping[str, Any], robot: RobotController | None
    ) -> list[SimulationObservation]:
        if not isinstance(trial, Mapping):
            raise TypeError("trial must be a mapping.")
        validate_trial(trial)
        steps = trial.get("steps", DEFAULT_LOOP_STEPS)
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError("trial 'steps' must be a non-negative integer.")
        command: dict[str, Any] = {}
        if robot is not None:
            command = trial.get("command") or {}
            if not isinstance(command, Mapping):
                raise TypeError("trial 'command' must be a mapping.")
            command = copy.deepcopy(dict(command))
        name = screencast.file_name(trial) if self._media_dir is not None else None
        self._reset()
        cast = None
        if name is not None:
            cast = screencast.Screencast(self._model, self._media_dir, name, self._base_body)
        try:
            observations = self._loop(steps, command, robot, cast)
        except BaseException:
            if cast is not None:
                cast.abort()
            raise
        if cast is None:
            return observations
        # The reference goes on the last observation: the file is complete only now.
        last = observations[-1]
        observations[-1] = SimulationObservation(
            step=last.step,
            time_s=last.time_s,
            values={**last.values, "media": [cast.finish()]},
        )
        return observations

    def _loop(
        self,
        steps: int,
        command: dict[str, Any],
        robot: RobotController | None,
        cast: screencast.Screencast | None,
    ) -> list[SimulationObservation]:
        observations = [self._observe(0)]
        if cast is not None:
            cast.capture(self._data)
        for tick in range(1, steps + 1):
            if robot is not None:
                sensors = copy.deepcopy(observations[-1].values)
                try:
                    returned = robot.control(sensors, copy.deepcopy(command)) or {}
                except EndTrial:
                    # The runner ended the trial on this tick: keep the recording so far.
                    return observations
                self._apply(returned)
            for _ in range(self._period_steps):
                before = _warning_counts(self._data)
                before_time = float(self._data.time)
                mujoco.mj_step(self._model, self._data)
                problem = _instability(self._data, before)
                if problem:
                    raise RuntimeError(
                        f"MuJoCo instability during control period {tick} "
                        f"at time {before_time:.9f} s: {problem}."
                    )
            observations.append(self._observe(tick))
            if cast is not None:
                cast.capture(self._data)
        return observations

    def _reset(self) -> None:
        keyframe = None if self._robot_model is None else self._robot_model.get("keyframe")
        if keyframe:
            key_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_KEY, keyframe)
            mujoco.mj_resetDataKeyframe(self._model, self._data, key_id)
        else:
            mujoco.mj_resetData(self._model, self._data)
        if self._start is not None:
            _place_base(self._model, self._data, self._base_body, self._start)
        self._targets = {}
        mujoco.mj_forward(self._model, self._data)

    def _apply(self, returned: Any) -> None:
        if not isinstance(returned, Mapping):
            raise TypeError("robot.control() must return a mapping of actuator targets.")
        # livingproof-sim's check: numbers only, finite, and only the model's actuators. It
        # raises ContractValidationError whose key is the actuator name.
        validate_targets(returned, self._robot_model)
        if not returned:
            return
        self._targets = {name: float(value) for name, value in returned.items()}
        for name, index in self._actuators.items():
            self._data.ctrl[index] = self._targets.get(name, 0.0)

    def _observe(self, step: int) -> SimulationObservation:
        body = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, self._base_body)
        return SimulationObservation(
            step=step,
            time_s=round(float(self._data.time), 9),
            values={
                "sensors": self._sensor_values(),
                "joints": self._joint_values(),
                "base_pose": {
                    "position": [float(value) for value in self._data.xpos[body]],
                    "quaternion": [float(value) for value in self._data.xquat[body]],
                },
                "contacts": self._contacts(),
            },
        )

    def _sensor_values(self) -> dict[str, list[float]]:
        values = {}
        for name, index in self._sensors.items():
            address = int(self._model.sensor_adr[index])
            width = int(self._model.sensor_dim[index])
            values[name] = [
                float(self._data.sensordata[address + offset]) for offset in range(width)
            ]
        return values

    def _joint_values(self) -> dict[str, dict[str, float | list[float]]]:
        values = {}
        for name, index in self._joints.items():
            npos, nvel = _JOINT_WIDTH[int(self._model.jnt_type[index])]
            position = int(self._model.jnt_qposadr[index])
            velocity = int(self._model.jnt_dofadr[index])
            pos = [float(self._data.qpos[position + offset]) for offset in range(npos)]
            vel = [float(self._data.qvel[velocity + offset]) for offset in range(nvel)]
            values[name] = {
                "position": pos[0] if npos == 1 else pos,
                "velocity": vel[0] if nvel == 1 else vel,
            }
        return values

    def _contacts(self) -> list[dict[str, Any]]:
        found = []
        for index in range(self._data.ncon):
            contact = self._data.contact[index]
            names = []
            for geom in (int(contact.geom1), int(contact.geom2)):
                name = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
                names.append(name)
            if sum(name in self._world_geoms for name in names) != 1:
                continue
            geom_a, geom_b = sorted(self._world_geoms.get(name, name) for name in names)
            found.append({"geom_a": geom_a, "geom_b": geom_b, "depth": -float(contact.dist)})
        found.sort(key=lambda item: (item["geom_a"], item["geom_b"], item["depth"]))
        return found


def _world_request(world: Any) -> tuple[dict[str, Any], str, str, str]:
    """The contract's ``world`` value, as the realization consumes it.

    ``spec`` is the parsed world document and ``sha256`` is the digest of the
    file the caller parsed. Optional ``id`` and ``version`` are the names the
    caller used; they must match the document. An id and version alone are
    refused. Nothing here opens or replaces a world.
    """
    if not isinstance(world, Mapping) or "spec" not in world or "sha256" not in world:
        raise ValueError(
            "setup config 'world' must include the parsed world spec as 'spec' and the "
            "sha256 of the file the caller parsed as 'sha256'. This simulator does not "
            "fetch or substitute a world."
        )
    spec = world["spec"]
    if not isinstance(spec, Mapping):
        raise TypeError("world 'spec' must be the parsed world document.")
    spec = copy.deepcopy(dict(spec))
    digest = world["sha256"]
    if not isinstance(digest, str):
        raise ValueError("world 'sha256' must be 64 lowercase hex characters.")
    spec_id = spec.get("id")
    spec_version = spec.get("content_version")
    named_id = world["id"] if "id" in world else spec_id
    named_version = world["version"] if "version" in world else spec_version
    if named_id != spec_id or named_version != spec_version:
        raise Mismatch(
            "MISMATCH: the caller named "
            f"id {named_id!r} version {named_version!r} "
            "but the world spec is "
            f"id {spec_id!r} version {spec_version!r}"
        )
    if not isinstance(spec_id, str) or not isinstance(spec_version, str):
        raise Mismatch(
            "MISMATCH: the world spec id and content_version must be strings, "
            f"got id {spec_id!r} version {spec_version!r}"
        )
    return spec, spec_id, spec_version, digest


def _start_pose(
    spec: Mapping[str, Any],
    model: mujoco.MjModel,
    robot_model: dict[str, Any] | None,
    start: str | None,
) -> tuple[float, float, float, float] | None:
    """The (x, y, z, yaw degrees) of the pose place ``start``, checked against the compiled model.

    ``None`` for no start place. Refused with ``ContractValidationError`` (key ``start``)
    when the world has no pose place of that name, or when the base cannot be moved there:
    a robot's base body needs its own free joint. Without a robot the probe sphere slides to
    the place; a sphere has no heading, so its yaw is not applied.
    """
    if start is None:
        return None
    places = spec.get("places")
    place = next(
        (
            item
            for item in (places if isinstance(places, list) else ())
            if isinstance(item, Mapping)
            and item.get("name") == start
            and item.get("type") == "pose"
        ),
        None,
    )
    if place is None:
        raise ContractValidationError(
            f"setup config 'start' {start!r} is not a pose place in the world.", key="start"
        )
    x = float(place["position"][0])
    y = float(place["position"][1])
    z = float(place["position"][2])
    if robot_model is None:
        return x, y, z, 0.0
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, robot_model["base_body"])
    first = int(model.body_jntadr[body])
    if int(model.body_jntnum[body]) < 1 or int(model.jnt_type[first]) != int(
        mujoco.mjtJoint.mjJNT_FREE
    ):
        raise ContractValidationError(
            f"start place {start!r} cannot be applied: base body {robot_model['base_body']!r} "
            "has no free joint to place.",
            key="start",
        )
    return x, y, z, float(place["yaw_deg"])


def _place_base(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    base_body: str,
    pose: tuple[float, float, float, float],
) -> None:
    """Move the base to the start place after a reset: x, y, yaw, and any surface z offset.

    The reset (the keyframe, or the model's default state) holds the joint pose and the
    standing base height above a z = 0 floor. For an elevated pose place (z > 0, such as a
    livingproof-world/0.4 landing or ramp top), z is added to that standing height. A
    robot's yaw turns the base orientation it has; the probe only slides.
    """
    x, y, z, yaw_deg = pose
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, base_body)
    if body >= 0 and int(model.body_jntnum[body]) >= 1:
        joint = int(model.body_jntadr[body])
        if int(model.jnt_type[joint]) == int(mujoco.mjtJoint.mjJNT_FREE):
            address = int(model.jnt_qposadr[joint])
            data.qpos[address] = x
            data.qpos[address + 1] = y
            if z != 0.0:
                data.qpos[address + 2] = float(data.qpos[address + 2]) + z
            turned = np.zeros(4)
            mujoco.mju_mulQuat(
                turned,
                np.array(realization.yaw_quat(yaw_deg)),
                data.qpos[address + 3 : address + 7].copy(),
            )
            data.qpos[address + 3 : address + 7] = turned
            return
    for axis, value in (("probe-x", x), ("probe-y", y), ("probe-z", z)):
        if axis == "probe-z" and value == 0.0:
            continue
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, axis)
        if joint >= 0:
            data.qpos[int(model.jnt_qposadr[joint])] = value


def _check_robots_own_model(described: Any) -> None:
    """Check ``robot.model().to_config()`` as setup checks its ``robot_model``.

    livingproof-sim's setup schema is where the robot model schema is applied, so the
    robot's own model goes through ``validate_setup`` inside an otherwise minimal setup
    config. Only ``robot_model`` can fail there, and the error ``key`` is the same dotted
    path (for example ``robot_model.keyframe``) a setup refusal gives.
    """
    validate_setup({"trial": "robot-model", "world": None, "robot": None, "robot_model": described})


def _robot_model(raw: Any) -> dict[str, Any] | None:
    """Check the contract's ``robot_model`` and the file it names. ``None`` means no robot."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise TypeError("setup config 'robot_model' must be a mapping.")
    model = dict(raw)
    _control_dt(model)
    path_value = model.get("path")
    digest = model.get("sha256")
    if not isinstance(path_value, str) or not path_value:
        raise ValueError("robot_model 'path' must be the model file path.")
    if not isinstance(digest, str):
        raise ValueError("robot_model 'sha256' must be 64 lowercase hex characters.")
    path = Path(path_value)
    if not path.is_file():
        raise ValueError(f"robot_model path {path_value!r} is not a file.")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != digest:
        raise ValueError(
            f"robot_model sha256 does not match {path_value}: expected {digest}, got {actual}."
        )
    suffix = path.suffix.lower()
    fmt = model.get("format", "mjcf" if suffix == ".xml" else suffix.lstrip("."))
    if fmt != "mjcf" or suffix != ".xml":
        raise ValueError(
            "robot_model must be format 'mjcf' and an .xml file; "
            f"got format {fmt!r} and {path.name!r}."
        )
    base = model.get("base_body")
    if not isinstance(base, str) or not base:
        raise ValueError("robot_model 'base_body' must name the robot base body.")
    for key in ("actuators", "sensors"):
        names = model.get(key, ())
        if isinstance(names, str) or not isinstance(names, (list, tuple)):
            raise TypeError(f"robot_model {key!r} must be a list of names.")
        if not all(isinstance(name, str) and name for name in names):
            raise TypeError(f"robot_model {key!r} must be a list of names.")
        model[key] = list(names)
    keyframe = model.get("keyframe")
    if keyframe is not None and not isinstance(keyframe, str):
        raise TypeError("robot_model 'keyframe' must be a string.")
    model["format"] = "mjcf"
    model["path"] = str(path)
    return model


def _attach_robot(world: mujoco.MjSpec, path: str) -> None:
    """Add the robot MJCF at the world origin so its coordinates stay in the spec frame.

    An empty name prefix keeps the body, joint, actuator and sensor names the
    caller wrote in ``robot_model``. MuJoCo warns that an empty prefix can hinder
    saving the combined model; this simulator does not save it.

    Robot geoms with ``contype == 0`` and ``conaffinity == 0`` are given
    ``conaffinity = 2`` (with ``contype = 0``), and world geoms are given bit 1
    in ``contype`` and ``conaffinity``, so every robot geom can collide with the
    world (walls and floor) without turning on robot self-collision.
    """
    for geom in world.geoms:
        geom.contype |= 2
        geom.conaffinity |= 2
    frame = world.worldbody.add_frame(pos=[0.0, 0.0, 0.0], quat=[1.0, 0.0, 0.0, 0.0])
    child = mujoco.MjSpec.from_file(path)
    for geom in child.geoms:
        if geom.contype == 0 and geom.conaffinity == 0:
            geom.conaffinity = 2
    world.attach(child, frame=frame, prefix="")


def _compile(world: mujoco.MjSpec) -> mujoco.MjModel:
    """Compile, ignoring only MuJoCo's empty-prefix notice. Any other warning is an error."""

    def note(message) -> None:
        text = str(message)
        if "empty prefix" in text:
            return
        raise RuntimeError(f"MuJoCo model warning: {text[:2000]}")

    mujoco.set_mju_user_warning(note)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Attaching a spec with an empty prefix",
                category=UserWarning,
            )
            return world.compile()
    finally:
        mujoco.set_mju_user_warning(None)


def _require_names(model: mujoco.MjModel, robot_model: dict[str, Any] | None) -> None:
    if robot_model is None:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, _PROBE_BODY) < 0:
            raise RuntimeError("the realized world has no probe body.")
        return
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, robot_model["base_body"]) < 0:
        raise ValueError(f"robot_model base_body {robot_model['base_body']!r} is not in the model.")
    keyframe = robot_model.get("keyframe")
    if keyframe and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, keyframe) < 0:
        raise ValueError(f"robot_model keyframe {keyframe!r} is not in the model.")
    for name in robot_model["actuators"]:
        actuator = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if actuator < 0:
            raise ValueError(f"robot_model actuator {name!r} is not in the model.")
        if int(model.actuator_trntype[actuator]) != int(mujoco.mjtTrn.mjTRN_JOINT):
            raise ValueError(f"robot_model actuator {name!r} does not drive a joint.")
    for name in robot_model["sensors"]:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name) < 0:
            raise ValueError(f"robot_model sensor {name!r} is not in the model.")


def _indexes(model: mujoco.MjModel, robot_model: dict[str, Any] | None):
    actuators: dict[str, int] = {}
    joints: dict[str, int] = {}
    sensors: dict[str, int] = {}
    if robot_model is None:
        return actuators, joints, sensors
    for name in robot_model["actuators"]:
        actuator = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        actuators[name] = actuator
        joint = int(model.actuator_trnid[actuator, 0])
        joints[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint)] = joint
    for name in robot_model["sensors"]:
        sensors[name] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    return actuators, joints, sensors


def _control_dt(robot_model: Mapping[str, Any]) -> float:
    control_dt_s = robot_model.get("control_dt_s")
    if control_dt_s is None:
        return DEFAULT_CONTROL_DT_S
    if not _is_number(control_dt_s) or control_dt_s <= 0:
        raise ValueError("robot_model 'control_dt_s' must be a positive number.")
    return float(control_dt_s)


def _period_steps(control_dt_s: float, timestep: float) -> int:
    count = int(round(control_dt_s / timestep))
    if count < 1 or abs(count * timestep - control_dt_s) > 1e-9:
        raise ValueError(
            f"control_dt_s {control_dt_s} is not a positive multiple of the "
            f"realized timestep {timestep}."
        )
    return count


def _is_number(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool)


def _warning_counts(data: mujoco.MjData) -> tuple[int, ...]:
    return tuple(int(data.warning[index].number) for index, _name in _INSTABILITY)


def _instability(data: mujoco.MjData, before: tuple[int, ...]) -> str | None:
    """Warnings MuJoCo incremented this step, and any non-finite state it left behind."""
    found = [
        name
        for (index, name), previous in zip(_INSTABILITY, before, strict=True)
        if int(data.warning[index].number) > previous
    ]
    for label, values in (("qpos", data.qpos), ("qvel", data.qvel), ("qacc", data.qacc)):
        if any(not math.isfinite(float(value)) for value in values):
            found.append(f"non-finite {label}")
    if not found:
        return None
    return ", ".join(found)
