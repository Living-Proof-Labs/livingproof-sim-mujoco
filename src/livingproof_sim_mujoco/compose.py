# SPDX-License-Identifier: Apache-2.0
"""Attach the caller's world spec to a robot model.

The caller passes the parsed world spec. This module checks that every declared
feature has a MuJoCo mapping and adds the world's wall boxes and named places
to the robot model. The robot package does not supply them, and nothing here
opens a world file.

Wall boxes are the world's own geometry (the same centres and half-sizes
``realization.to_mjcf`` writes). They stay out of the contact solver, which is how
clearance has been measured: ``mj_geomDistance`` against those geoms. Place
sites use the ``place:`` prefix ``initial_state`` reads.
"""

from __future__ import annotations

import tempfile
import threading
from pathlib import Path

import mujoco
import numpy as np

from livingproof_sim_mujoco.realization import Unsupported, add_world, supported

# A base whose x and y are this close to 0 is at the world origin.
_AT_ORIGIN = 1e-6
# Serializes the brief ``MjSpec.compile`` stand-in used to see which spec an
# adapter compiled. The stand-in calls the original function and records a spec
# only on the composing thread. It is removed before the lock is released.
_COMPILE_LOCK = threading.Lock()
_tls = threading.local()


def _scene_and_spec(robot, name: str):
    """``(scene, spec, directory)`` for the adapter scene.

    ``MjSpec.compile`` does not register an XML document, so ``mj_saveLastXML``
    cannot export those models. The spec is recorded only for this thread, and
    only while ``_COMPILE_LOCK`` is held. The stand-in calls the original
    ``compile``, so another thread still receives the model it compiled. The
    original function is put back before the lock is released. A model loaded
    from XML is saved before the lock is released, because the last XML is
    process-global. ``directory`` holds that XML's meshes.
    """
    captured: list = []
    _tls.specs = captured
    spec = None
    directory = None
    try:
        with _COMPILE_LOCK:
            real = mujoco.MjSpec.compile

            def spy(self, *args, **kwargs):
                model = real(self, *args, **kwargs)
                bucket = getattr(_tls, "specs", None)
                if bucket is not None:
                    bucket.append(self)
                return model

            mujoco.MjSpec.compile = spy
            try:
                scene = robot.scene(name)
            finally:
                mujoco.MjSpec.compile = real
            # Last XML is process-global. Read it before releasing the lock.
            if captured:
                spec = captured[-1]
            else:
                spec, directory = _spec_from_xml_model(scene.model)
    finally:
        _tls.specs = None
    return scene, spec, directory


def _spec_from_xml_model(model: mujoco.MjModel):
    """``(spec, directory)`` for a model loaded from XML.

    The directory holds meshes written beside the XML. The caller compiles
    before cleaning it up.
    """
    directory = tempfile.TemporaryDirectory()
    xml = Path(directory.name) / "robot.xml"
    try:
        mujoco.mj_saveLastXML(str(xml), model)
    except mujoco.FatalError as exc:
        directory.cleanup()
        raise SystemExit(
            "INCOMPATIBLE: the robot model could not be saved for composition "
            f"({exc}). The world was not attached."
        ) from exc
    try:
        spec = mujoco.MjSpec.from_file(str(xml))
    except Exception:
        directory.cleanup()
        raise
    return spec, directory


def _arrays_equal(left: np.ndarray, right: np.ndarray) -> bool:
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    if np.issubdtype(left.dtype, np.floating):
        return bool(np.allclose(left, right, rtol=0, atol=0, equal_nan=True))
    return bool(np.array_equal(left, right))


def _value_change(label: str, left, right) -> str | None:
    """One compiled value ``label`` that a recompile would replace, or None."""
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        if not _arrays_equal(left, right):
            return label
        return None
    if callable(left) or callable(right):
        return None
    if isinstance(left, (bool, np.bool_)):
        if bool(left) != bool(right):
            return f"{label} is {bool(left)} and a recompile is {bool(right)}"
        return None
    if isinstance(left, (int, float, np.integer, np.floating)) and isinstance(
        right, (int, float, np.integer, np.floating)
    ):
        if left != right:
            return f"{label} is {left} and a recompile is {right}"
    return None


def _model_change(original: mujoco.MjModel, recompiled: mujoco.MjModel) -> str | None:
    """A compiled value the recompile would drop, or None when the models match.

    Recompiling the spec loses edits made on the MjModel after ``compile``.
    Those edits are a different simulation from the one the adapter built.
    """
    for name in dir(original.opt):
        if name.startswith("_"):
            continue
        change = _value_change(
            f"opt.{name}", getattr(original.opt, name), getattr(recompiled.opt, name)
        )
        if change:
            return change
    for name in dir(original):
        if name.startswith("_"):
            continue
        change = _value_change(name, getattr(original, name), getattr(recompiled, name))
        if change:
            return change
    return None


def attach_world(
    model: mujoco.MjModel,
    world: dict,
    spec: mujoco.MjSpec | None = None,
    directory: tempfile.TemporaryDirectory | None = None,
):
    """Return ``(model, wall names)`` with the world's walls and places added.

    A world with a feature that has no MuJoCo mapping is UNSUPPORTED before the
    robot model is touched.

    ``spec`` is the spec the adapter compiled, or one rebuilt from its XML.
    ``directory`` holds meshes for that XML and is removed after compile.
    A recompile that would drop a change made on the compiled model is
    INCOMPATIBLE.
    """
    try:
        # Refuse a world this simulator cannot map before any robot is moved.
        supported(world)
    except Unsupported as exc:
        if directory is not None:
            directory.cleanup()
        raise SystemExit(str(exc)) from exc
    if spec is None:
        spec, directory = _spec_from_xml_model(model)
    try:
        change = _model_change(model, spec.compile())
        if change:
            raise SystemExit(
                "INCOMPATIBLE: the compiled robot model differs from a recompile of its "
                f"spec ({change}). Composing the world would drop that change. No trial "
                "was recorded. Set the value on the MjSpec before compile. "
                "Example: spec.option.timestep = 0.001, then spec.compile()"
            )
        walls = add_world(spec, world)
        compiled = spec.compile()
    finally:
        if directory is not None:
            directory.cleanup()
    return compiled, walls


def wall_names(world: dict) -> list[str]:
    return [g["name"] for g in world.get("geometry", []) if g.get("role") == "wall"]


def require_composed(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    world: dict,
    spawn: str,
    base_body: str,
) -> None:
    """Refuse a model with no declared walls, or a start at the origin.

    A scenario whose world has walls and a composed model that is missing
    any of them is INCOMPATIBLE. So is a robot base at the origin when the
    named start place is not the origin. Neither case is recorded as a pass.
    """
    names = wall_names(world)
    if names:
        missing = [
            name for name in names if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) < 0
        ]
        if missing:
            raise SystemExit(
                "INCOMPATIBLE: the world declares walls "
                f"{', '.join(names)} but the composed model is missing {', '.join(missing)}. "
                "No trial was recorded. The simulator adds those geoms from the world spec "
                "the caller passes. Example: compose.place(robot, name, world, spawn) with "
                "the parsed world.json."
            )
    place = next((p for p in world.get("places", []) if p.get("name") == spawn), None)
    if not isinstance(place, dict) or place.get("type") != "pose" or "position" not in place:
        raise SystemExit(
            f"INCOMPATIBLE: start place {spawn!r} is not a pose in the world spec. "
            "No trial was recorded. The scenario start must name a pose in that world."
        )
    pos = place["position"]
    place_at_origin = abs(float(pos[0])) <= _AT_ORIGIN and abs(float(pos[1])) <= _AT_ORIGIN
    base = data.xpos[model.body(base_body).id]
    at_origin = abs(float(base[0])) <= _AT_ORIGIN and abs(float(base[1])) <= _AT_ORIGIN
    if not place_at_origin and at_origin:
        raise SystemExit(
            "INCOMPATIBLE: start place "
            f"{spawn} is at ({float(pos[0])}, {float(pos[1])}) but the robot base is at "
            "the origin. No trial was recorded. initial_state must use the place compiled "
            "into the model, not the nominal pose at the origin. "
            "Example: initial_state(model, data, ctrl, 'spawn-entrance')"
        )


def place(robot, name: str, world: dict, spawn: str, start_offset=None):
    """Compose the world, place the robot, and refuse a missing wall or an origin start.

    Returns ``(model, data, ctrl, wall names)``. The policy is the caller's:
    this function does not step.
    """
    scene, spec, directory = _scene_and_spec(robot, name)
    model, walls = attach_world(scene.model, world, spec, directory)
    scene.model = model
    ctrl = robot.controller(name, scene)
    data = mujoco.MjData(model)
    if start_offset is None:
        robot.initial_state(model, data, ctrl, spawn)
    else:
        robot.initial_state(model, data, ctrl, spawn, start_offset=start_offset)
    require_composed(model, data, world, spawn, robot.base_body(name))
    return model, data, ctrl, walls
