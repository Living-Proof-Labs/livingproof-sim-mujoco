# SPDX-License-Identifier: Apache-2.0
"""Build a caller's world spec in MuJoCo through a declared realization.

World specs are neutral and live in livingproof-worlds. The caller resolves
one, parses its ``world.json`` and passes the document here with its sha256,
world id and content version. Nothing here opens a world file.

A realization (``realizations/<id>-<version>.mujoco.json``) holds the MuJoCo-only
settings for one world spec and declares the spec it builds: ``world_id``,
``world_version`` and ``world_format``. Translation refuses any other spec before
building a model. Geometry and named places come only from the spec; the
realization never overrides them.
"""

from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path
from xml.sax.saxutils import quoteattr

import mujoco

from livingproof_sim_mujoco import world_shapes

REALIZATIONS = Path(__file__).parent / "realizations"
SHA256 = re.compile(r"^[0-9a-f]{64}$")
# The probe body starts this far above the world origin (MuJoCo-only test equipment).
START_Z = 0.75
# Physics values every realization must use. They were fixed by the hallway probe contract
# deleted in #381 (hallway-probe.json), so a realization cannot drift from them unnoticed.
PINNED = {
    "option.gravity": ([0.0, 0.0, -9.81], lambda e: list(e["option"]["gravity"])),
    "option.timestep": (0.002, lambda e: e["option"]["timestep"]),
    "probe.radius": (0.1, lambda e: e["probe"]["radius"]),
    "probe.density": (1000.0, lambda e: e["probe"]["density"]),
    "probe.friction[0]": (0.1, lambda e: e["probe"]["friction"][0]),
    "probe.max_speed": (0.25, lambda e: e["probe"]["max_speed"]),
}
SUPPORTED_FORMAT = "livingproof-world/0.1"
FORMAT_04 = "livingproof-world/0.4"
# Format 0.2 ("Any layout") has the same keys as 0.1; every wall is still an
# axis-aligned box, so the same MJCF mapping applies.
# A world with `boundaries` (livingproof-worlds 0.5/0.6 contracts) declares the region a runner
# ends a trial at. The simulator never ends a trial, so `boundaries` is checked for shape and
# builds nothing: the walls, floor edges, and finish lines it names are the geometry built from `geometry`.
# Format 0.3 keeps those keys and adds a `traversals` list of
# {name, from, start, route, finish} naming existing places. Geometry and
# places still map the same way, so the named start, route and finish places
# are sites in the compiled model.
# Format 0.4 adds terrain/hazard geometry roles (`threshold`, `coaming`, `obstacle`,
# `step`, pitched `ramp` boxes and stepped `ramp` staircases) and optional `region.z`.
SUPPORTED_FORMATS = (
    SUPPORTED_FORMAT,
    "livingproof-world/0.2",
    "livingproof-world/0.3",
    FORMAT_04,
)
BASE_ROLES = ("floor", "wall")
RAISED_ROLES = ("threshold", "coaming", "obstacle", "step")
WORLD_04_ROLES = (*BASE_ROLES, *RAISED_ROLES, "ramp")
GEOMETRY_KEYS = {"name", "type", "role", "centre", "size"}
PITCHED_RAMP_KEYS = GEOMETRY_KEYS | {"axis", "pitch_deg"}
STEPPED_RAMP_KEYS = GEOMETRY_KEYS | {"axis", "steps", "uphill"}
PLACE_KEYS = {
    "segment": {"name", "type", "points", "reference"},
    "region": {"name", "type", "x", "y"},
    "polyline": {"name", "type", "points"},
    "pose": {"name", "type", "position", "yaw_deg"},
}
WORLD_04_PLACE_KEYS = {
    **PLACE_KEYS,
    "region": {"name", "type", "x", "y", "z"},
}
TRAVERSAL_KEYS = {"name", "from", "start", "route", "finish"}
TRAVERSAL_PLACE_FIELDS = ("from", "start", "route", "finish")
TRAVERSAL_PLACE_TYPES = {
    "from": "segment",
    "start": "pose",
    "route": "polyline",
    "finish": "segment",
}
WORLD_KEYS = {
    "format",
    "boundaries",
    "id",
    "content_version",
    "title",
    "description",
    "specification",
    "units",
    "frame",
    "dimensions",
    "geometry",
    "places",
    "traversals",
    "tolerances",
    "provenance",
    "license",
}
# Floor-contact and vertical-bound tolerances matching livingproof-worlds/0.4 and Gazebo.
_FLOOR_EPS = 1e-6
_BOUND_EPS = 1e-9

# Canonical MuJoCo-only realization settings (used by 0.1-0.4 realizations).
DEFAULT_REALIZATION_SETTINGS = {
    "note": (
        "MuJoCo-only settings. Geometry and named places come from the caller's world spec "
        "and are never overridden here."
    ),
    "option": {
        "timestep": 0.002,
        "integrator": "implicitfast",
        "gravity": [0.0, 0.0, -9.81],
        "cone": "pyramidal",
    },
    "contact": {
        "solref": [0.005, 1.0],
        "solimp": [0.95, 0.99, 0.001, 0.5, 2.0],
        "friction": [1.0, 0.005, 0.0001],
        "condim": 3,
        "margin": 0.0,
    },
    "probe": {
        "radius": 0.1,
        "density": 1000.0,
        "friction": [0.1, 0.005, 0.0001],
        "drive": "velocity servo on x and y slide joints",
        "kv": 200.0,
        "force_limit": 50.0,
        "max_speed": 0.25,
    },
}


class Unsupported(Exception):
    """A declared feature has no MuJoCo mapping; never ignore it."""

    def __init__(self, world_id: str, version_: str, feature: str):
        self.world_id, self.version, self.feature = world_id, version_, feature
        super().__init__(f"UNSUPPORTED: {world_id} {version_}: {feature}")


class Mismatch(Exception):
    """The spec is not the one the realization declares, or not the one the caller named."""


def _identity(world_id, world_version, world_format) -> str:
    return f"id {world_id!r} version {world_version!r} format {world_format!r}"


def default_realization(
    world_id: str, world_version: str, *, world_format: str = FORMAT_04
) -> dict:
    """Build a declared MuJoCo realization dictionary using the canonical pinned settings."""
    return {
        "world_id": world_id,
        "world_version": world_version,
        "world_format": world_format,
        **copy.deepcopy(DEFAULT_REALIZATION_SETTINGS),
    }


def load_realization(world_id: str, world_version: str, *, root: Path | None = None) -> dict:
    """The realization that declares ``world_id`` and ``world_version``; UNSUPPORTED otherwise."""
    directory = REALIZATIONS if root is None else root
    known = []
    for path in sorted(directory.glob("*.mujoco.json")):
        realization = json.loads(path.read_text())
        declared = (realization.get("world_id"), realization.get("world_version"))
        if declared == (world_id, world_version):
            return realization
        known.append(" ".join(map(str, declared)))
    raise Unsupported(
        world_id,
        world_version,
        f"no MuJoCo realization; realizations build {', '.join(known)}",
    )


def resolve_realization(world: object, world_id: str, world_version: str) -> dict:
    """The shipped realization for the named world, else the generic 0.4 one.

    A shipped ``realizations/<id>-<version>.mujoco.json`` always wins. When none declares
    the named world and the caller's spec is ``livingproof-world/0.4``, the world builds
    through ``default_realization`` (the canonical pinned MuJoCo settings), so every valid
    0.4 spec is realized without a per-version file. Any other spec with no shipped
    realization stays UNSUPPORTED.
    """
    try:
        return load_realization(world_id, world_version)
    except Unsupported:
        if isinstance(world, dict) and world.get("format") == FORMAT_04:
            return default_realization(world_id, world_version, world_format=FORMAT_04)
        raise


def require_match(world: dict, realization: dict, *, world_id: str, world_version: str) -> None:
    """Refuse a spec the caller did not name, or one the realization does not declare."""
    received = (world.get("id"), world.get("content_version"), world.get("format"))
    named = (world_id, world_version, world.get("format"))
    if received != named:
        raise Mismatch(
            f"MISMATCH: the caller named {_identity(*named)} "
            f"but the world spec is {_identity(*received)}"
        )
    expected = tuple(realization.get(k) for k in ("world_id", "world_version", "world_format"))
    if received != expected:
        raise Mismatch(
            f"MISMATCH: the realization builds {_identity(*expected)} "
            f"but received {_identity(*received)}"
        )


def _shape(fid: str, ver: str, value, check):
    """Run a world_shapes check, mapping WorldShapeError to Unsupported."""
    try:
        return check(value)
    except world_shapes.WorldShapeError as exc:
        raise Unsupported(fid, ver, str(exc)) from exc


def is_pitched_ramp(geometry: dict) -> bool:
    """True when ``geometry`` is a livingproof-world/0.4 pitched ramp box."""
    return geometry.get("role") == "ramp" and geometry.get("type") == "box"


def is_stepped_ramp(geometry: dict) -> bool:
    """True when ``geometry`` is a livingproof-world/0.4 stepped ramp staircase."""
    return geometry.get("role") == "ramp" and geometry.get("type") == "steps"


def _axis_index(geometry: dict) -> int:
    return 0 if geometry["axis"] == "x" else 1


def pitched_ramp_box(geometry: dict) -> tuple[list[float], list[float]]:
    """Return ``(local_size, quat)`` for a livingproof-world/0.4 pitched ramp in MuJoCo.

    In livingproof-world/0.4, ``size`` is ``[length, width, thickness]`` in the ramp's
    own frame where ``length`` runs along ``axis`` and positive ``pitch_deg`` raises the
    ``+axis`` end. MuJoCo quaternions are ``[w, x, y, z]``:

    * ``axis == "x"``: local size ``[length, width, thickness]``, rotation about ``+y``
      by ``-pitch_deg`` (``[cos(theta/2), 0, -sin(theta/2), 0]``).
    * ``axis == "y"``: local size ``[width, length, thickness]``, rotation about ``+x``
      by ``+pitch_deg`` (``[cos(theta/2), sin(theta/2), 0, 0]``).
    """
    length, width, thickness = (float(v) for v in geometry["size"])
    half = math.radians(float(geometry["pitch_deg"])) / 2.0
    if geometry["axis"] == "x":
        return [length, width, thickness], [math.cos(half), 0.0, -math.sin(half), 0.0]
    return [width, length, thickness], [math.cos(half), math.sin(half), 0.0, 0.0]


def pitched_ramp_corners(geometry: dict) -> list[tuple[float, float, float]]:
    """The eight corners of a pitched ramp box, in world coordinates."""
    axis = _axis_index(geometry)
    centre = geometry["centre"]
    length, width, thickness = (float(v) for v in geometry["size"])
    theta = math.radians(float(geometry["pitch_deg"]))
    cos, sin = math.cos(theta), math.sin(theta)
    corners: list[tuple[float, float, float]] = []
    for su in (-1.0, 1.0):
        for sv in (-1.0, 1.0):
            for sw in (-1.0, 1.0):
                u, v, w = su * length / 2.0, sv * width / 2.0, sw * thickness / 2.0
                along = u * cos - w * sin
                z = float(centre[2]) + u * sin + w * cos
                point = [0.0, 0.0, z]
                point[axis] = float(centre[axis]) + along
                point[1 - axis] = float(centre[1 - axis]) + v
                corners.append((point[0], point[1], point[2]))
    return corners


def stepped_ramp_steps(geometry: dict) -> list[dict]:
    """Expand a stepped ramp into its equal axis-aligned step boxes (low to high)."""
    axis = _axis_index(geometry)
    count = int(geometry["steps"])
    centre_in = geometry["centre"]
    size_in = geometry["size"]
    run = float(size_in[axis]) / count
    rise = float(size_in[2]) / count
    base = float(centre_in[2]) - float(size_in[2]) / 2.0
    sign = 1.0 if geometry["uphill"] == "+" else -1.0
    start = float(centre_in[axis]) - sign * float(size_in[axis]) / 2.0
    boxes: list[dict] = []
    for k in range(count):
        lo, hi = sorted((start + sign * k * run, start + sign * (k + 1) * run))
        height = (k + 1) * rise
        centre = [0.0, 0.0, base + height / 2.0]
        size = [0.0, 0.0, height]
        centre[axis], size[axis] = (lo + hi) / 2.0, run
        centre[1 - axis], size[1 - axis] = (
            float(centre_in[1 - axis]),
            float(size_in[1 - axis]),
        )
        boxes.append(
            {
                "name": f"{geometry['name']}-step-{k + 1}",
                "centre": centre,
                "size": size,
            }
        )
    return boxes


def geom_world_names(world: dict) -> dict[str, str]:
    """Map every compiled MuJoCo world geom name to its declared world geometry name.

    Regular boxes and pitched ramps map to themselves. Each step geom of a stepped ramp
    (``<name>-step-<k>``) maps back to the stepped ramp's declared ``name`` so contact
    reports always name the world document's geometry verbatim.
    """
    mapping: dict[str, str] = {}
    for g in world["geometry"]:
        name = g["name"]
        if is_stepped_ramp(g):
            for step in stepped_ramp_steps(g):
                mapping[step["name"]] = name
        else:
            mapping[name] = name
    return mapping


def _check_place_z(fid: str, ver: str, z: float, label: str, wall_height: float) -> None:
    if z < 0.0:
        raise Unsupported(fid, ver, f"{label} z must be >= 0 (got {z!r})")
    if z >= wall_height - _BOUND_EPS:
        raise Unsupported(fid, ver, f"{label} z = {z!r} must be below wall_height {wall_height!r}")


def _supported_world_04(fid: str, ver: str, world: dict) -> None:
    """Validate livingproof-world/0.4 geometry, places, boundaries, and traversals."""
    dimensions = world.get("dimensions")
    wall_height_raw = dimensions.get("wall_height") if isinstance(dimensions, dict) else None
    wall_height = _shape(
        fid,
        ver,
        wall_height_raw,
        lambda v: world_shapes.require_number(v, "dimensions.wall_height"),
    )
    if wall_height <= 0.0:
        raise Unsupported(fid, ver, f"dimensions.wall_height must be > 0 (got {wall_height!r})")

    geometries = world.get("geometry")
    if not isinstance(geometries, list) or not geometries:
        raise Unsupported(fid, ver, "geometry must be a non-empty list")

    seen_geom_names: set[str] = set()
    compiled_geom_names: set[str] = set()
    for index, item in enumerate(geometries):
        g = _shape(
            fid, ver, item, lambda v, i=index: world_shapes.require_object(v, f"geometry[{i}]")
        )
        name = _shape(
            fid,
            ver,
            g.get("name"),
            lambda v, i=index: world_shapes.require_non_empty_string(v, f"geometry[{i}] name"),
        )
        if name in seen_geom_names:
            raise Unsupported(fid, ver, f"duplicate geometry name {name!r}")
        seen_geom_names.add(name)

        role = g.get("role")
        if role not in WORLD_04_ROLES:
            raise Unsupported(fid, ver, f"geometry {name!r} role {role!r}")
        gtype = g.get("type")

        if role in BASE_ROLES or role in RAISED_ROLES:
            if gtype != "box":
                raise Unsupported(fid, ver, f"geometry {name!r} type {gtype!r}")
            for key in sorted(set(g) - GEOMETRY_KEYS):
                raise Unsupported(fid, ver, f"geometry {name!r} field {key!r}")
            _shape(
                fid,
                ver,
                g,
                lambda v, i=index: world_shapes.require_geometry_item(
                    v, keys=GEOMETRY_KEYS, label=f"geometry[{i}]"
                ),
            )
            if role in RAISED_ROLES:
                bottom = float(g["centre"][2]) - 0.5 * float(g["size"][2])
                top = float(g["centre"][2]) + 0.5 * float(g["size"][2])
                if abs(bottom) > _FLOOR_EPS:
                    raise Unsupported(
                        fid,
                        ver,
                        f"geometry {name!r} ({role}) must stand on the floor "
                        f"(bottom at z = 0, got {bottom!r})",
                    )
                if top >= wall_height - _BOUND_EPS:
                    raise Unsupported(
                        fid,
                        ver,
                        f"geometry {name!r} ({role}) top z = {top!r} must be below "
                        f"wall_height {wall_height!r}",
                    )
            if name in compiled_geom_names:
                raise Unsupported(fid, ver, f"geometry name collision {name!r}")
            compiled_geom_names.add(name)
        elif gtype == "box":
            for key in sorted(set(g) - PITCHED_RAMP_KEYS):
                raise Unsupported(fid, ver, f"geometry {name!r} field {key!r}")
            _shape(
                fid,
                ver,
                g,
                lambda v, i=index: world_shapes.require_geometry_item(
                    v, keys=PITCHED_RAMP_KEYS, label=f"geometry[{i}]"
                ),
            )
            if g.get("axis") not in ("x", "y"):
                raise Unsupported(fid, ver, f"geometry {name!r} axis {g.get('axis')!r}")
            pitch_deg = _shape(
                fid,
                ver,
                g.get("pitch_deg"),
                lambda v, n=name: world_shapes.require_number(v, f"geometry {n!r} pitch_deg"),
            )
            if abs(pitch_deg) <= _BOUND_EPS or abs(pitch_deg) > 45.0:
                raise Unsupported(fid, ver, f"geometry {name!r} pitch_deg {pitch_deg!r}")
            zs = [corner[2] for corner in pitched_ramp_corners(g)]
            if min(zs) < -_FLOOR_EPS:
                raise Unsupported(
                    fid,
                    ver,
                    f"geometry {name!r} (ramp) extends below floor (min z = {min(zs)!r})",
                )
            if max(zs) >= wall_height - _BOUND_EPS:
                raise Unsupported(
                    fid,
                    ver,
                    f"geometry {name!r} (ramp) top z = {max(zs)!r} must be below "
                    f"wall_height {wall_height!r}",
                )
            if name in compiled_geom_names:
                raise Unsupported(fid, ver, f"geometry name collision {name!r}")
            compiled_geom_names.add(name)
        elif gtype == "steps":
            for key in sorted(set(g) - STEPPED_RAMP_KEYS):
                raise Unsupported(fid, ver, f"geometry {name!r} field {key!r}")
            _shape(
                fid,
                ver,
                g,
                lambda v, i=index: world_shapes.require_geometry_item(
                    v, keys=STEPPED_RAMP_KEYS, label=f"geometry[{i}]"
                ),
            )
            if g.get("axis") not in ("x", "y"):
                raise Unsupported(fid, ver, f"geometry {name!r} axis {g.get('axis')!r}")
            steps = g.get("steps")
            if isinstance(steps, bool) or not isinstance(steps, int) or steps < 2:
                raise Unsupported(fid, ver, f"geometry {name!r} steps {steps!r}")
            if g.get("uphill") not in ("+", "-"):
                raise Unsupported(fid, ver, f"geometry {name!r} uphill {g.get('uphill')!r}")
            bottom = float(g["centre"][2]) - 0.5 * float(g["size"][2])
            top = float(g["centre"][2]) + 0.5 * float(g["size"][2])
            if abs(bottom) > _FLOOR_EPS:
                raise Unsupported(
                    fid,
                    ver,
                    f"geometry {name!r} (ramp) must stand on the floor "
                    f"(bottom at z = 0, got {bottom!r})",
                )
            if top >= wall_height - _BOUND_EPS:
                raise Unsupported(
                    fid,
                    ver,
                    f"geometry {name!r} (ramp) top z = {top!r} must be below "
                    f"wall_height {wall_height!r}",
                )
            for step in stepped_ramp_steps(g):
                step_name = step["name"]
                if step_name in compiled_geom_names or step_name in seen_geom_names:
                    raise Unsupported(fid, ver, f"geometry name collision {step_name!r}")
                compiled_geom_names.add(step_name)
        else:
            raise Unsupported(fid, ver, f"geometry {name!r} type {gtype!r}")

    places = world.get("places")
    if not isinstance(places, list) or not places:
        raise Unsupported(fid, ver, "places must be a non-empty list")

    seen_place_names: set[str] = set()
    for index, item in enumerate(places):
        p = _shape(
            fid, ver, item, lambda v, i=index: world_shapes.require_object(v, f"places[{i}]")
        )
        name = _shape(
            fid,
            ver,
            p.get("name"),
            lambda v, i=index: world_shapes.require_non_empty_string(v, f"places[{i}] name"),
        )
        if name in seen_place_names:
            raise Unsupported(fid, ver, f"duplicate places name {name!r}")
        seen_place_names.add(name)

        kind = p.get("type")
        allowed = WORLD_04_PLACE_KEYS.get(kind)
        if allowed is None:
            raise Unsupported(fid, ver, f"place {name!r} type {kind!r}")
        for key in sorted(set(p) - allowed):
            raise Unsupported(fid, ver, f"place {name!r} field {key!r}")

        if kind == "region":
            _shape(
                fid,
                ver,
                p.get("x"),
                lambda v, n=name: world_shapes.require_interval(v, f"place {n!r} x"),
            )
            _shape(
                fid,
                ver,
                p.get("y"),
                lambda v, n=name: world_shapes.require_interval(v, f"place {n!r} y"),
            )
            if "z" in p:
                z_val = _shape(
                    fid,
                    ver,
                    p["z"],
                    lambda v, n=name: world_shapes.require_number(v, f"place {n!r} z"),
                )
                _check_place_z(fid, ver, z_val, f"place {name!r}", wall_height)
        elif kind == "pose":
            pos = _shape(
                fid,
                ver,
                p.get("position"),
                lambda v, n=name: world_shapes.vector3(v, f"place {n!r} position"),
            )
            _check_place_z(fid, ver, pos[2], f"place {name!r} position", wall_height)
            _shape(
                fid,
                ver,
                p.get("yaw_deg"),
                lambda v, n=name: world_shapes.require_number(v, f"place {n!r} yaw_deg"),
            )
        elif kind == "segment":
            pts = _shape(
                fid,
                ver,
                p.get("points"),
                lambda v, n=name: world_shapes.points3(v, f"place {n!r} points", count=2),
            )
            for idx, pt in enumerate(pts):
                _check_place_z(fid, ver, pt[2], f"place {name!r} points[{idx}]", wall_height)
            ref = _shape(
                fid,
                ver,
                p.get("reference"),
                lambda v, n=name: world_shapes.vector3(v, f"place {n!r} reference"),
            )
            _check_place_z(fid, ver, ref[2], f"place {name!r} reference", wall_height)
        elif kind == "polyline":
            pts = _shape(
                fid,
                ver,
                p.get("points"),
                lambda v, n=name: world_shapes.points3(v, f"place {n!r} points", minimum=2),
            )
            for idx, pt in enumerate(pts):
                _check_place_z(fid, ver, pt[2], f"place {name!r} points[{idx}]", wall_height)

    if "boundaries" in world:
        _shape(fid, ver, world["boundaries"], world_shapes.require_boundaries)
    _supported_traversals(fid, ver, world, check_place_types=True)


def supported(world: dict) -> None:
    """Raise Unsupported for the first declared feature this realization cannot map."""
    fid, ver = world.get("id", "?"), world.get("content_version", "?")
    world_format = world.get("format")
    if world_format not in SUPPORTED_FORMATS:
        raise Unsupported(fid, ver, f"world format {world_format!r}")
    for key in sorted(set(world) - WORLD_KEYS):
        raise Unsupported(fid, ver, f"top-level field {key!r}")
    if world.get("units") != "m":
        raise Unsupported(fid, ver, f"units {world.get('units')!r}")
    if world_format == FORMAT_04:
        _supported_world_04(fid, ver, world)
        return
    for field in ("geometry", "places"):
        if not isinstance(world.get(field), list):
            raise Unsupported(
                fid,
                ver,
                f"missing {field}" if field not in world else f"{field} is not a list",
            )
    for index, item in enumerate(world["geometry"]):
        g = _shape(
            fid,
            ver,
            item,
            lambda value, i=index: world_shapes.require_geometry_item(
                value, keys=GEOMETRY_KEYS, label=f"geometry[{i}]"
            ),
        )
        if g.get("type") != "box":
            raise Unsupported(fid, ver, f"geometry {g.get('name')!r} type {g.get('type')!r}")
        if g.get("role") not in BASE_ROLES:
            raise Unsupported(fid, ver, f"geometry {g.get('name')!r} role {g.get('role')!r}")
        for key in sorted(set(g) - GEOMETRY_KEYS):
            raise Unsupported(fid, ver, f"geometry {g.get('name')!r} field {key!r}")
    for index, item in enumerate(world["places"]):
        p = _shape(
            fid,
            ver,
            item,
            lambda value, i=index: world_shapes.require_place_item(value, f"places[{i}]"),
        )
        allowed = PLACE_KEYS.get(p.get("type"))
        if allowed is None:
            raise Unsupported(fid, ver, f"place {p.get('name')!r} type {p.get('type')!r}")
        for key in sorted(set(p) - allowed):
            raise Unsupported(fid, ver, f"place {p.get('name')!r} field {key!r}")
    _shape(fid, ver, world, world_shapes.require_unique_names)
    if "boundaries" in world:
        _shape(fid, ver, world["boundaries"], world_shapes.require_boundaries)
    if world_format == "livingproof-world/0.3":
        _supported_traversals(fid, ver, world)


def _supported_traversals(
    fid: str, ver: str, world: dict, *, check_place_types: bool = False
) -> None:
    """Refuse a 0.3/0.4 world whose traversals are missing, malformed, or name unknown places."""
    traversals = world.get("traversals")
    if not isinstance(traversals, list) or not traversals:
        raise Unsupported(fid, ver, "traversals must be a non-empty list")
    declared = {
        p.get("name"): p.get("type")
        for p in world["places"]
        if isinstance(p, dict) and isinstance(p.get("name"), str)
    }
    seen_names: set[str] = set()
    for item in traversals:
        if not isinstance(item, dict):
            raise Unsupported(fid, ver, "traversal item is not an object")
        missing = TRAVERSAL_KEYS - set(item)
        extra = set(item) - TRAVERSAL_KEYS
        name = item.get("name", "?")
        if missing:
            raise Unsupported(fid, ver, f"traversal {name!r} missing {sorted(missing)[0]}")
        if extra:
            raise Unsupported(fid, ver, f"traversal {name!r} has extra field {sorted(extra)[0]}")
        name = _shape(
            fid,
            ver,
            item.get("name"),
            lambda value: world_shapes.require_non_empty_string(value, "traversal name")
            if check_place_types
            else world_shapes.require_string(value, "traversal name"),
        )
        if check_place_types:
            if name in seen_names:
                raise Unsupported(fid, ver, f"duplicate traversal name {name!r}")
            seen_names.add(name)
        for role in TRAVERSAL_PLACE_FIELDS:
            place = _shape(
                fid,
                ver,
                item[role],
                lambda value, r=role: world_shapes.require_string(value, f"traversal {r}"),
            )
            if place not in declared:
                raise Unsupported(fid, ver, f"traversal {name!r} {role} {place!r} is not a place")
            if check_place_types:
                expected_type = TRAVERSAL_PLACE_TYPES[role]
                actual_type = declared[place]
                if actual_type != expected_type:
                    raise Unsupported(
                        fid,
                        ver,
                        f"traversal {name!r} {role} {place!r} must be a {expected_type} place "
                        f"(got {actual_type!r})",
                    )
        if check_place_types and item["from"] == item["finish"]:
            raise Unsupported(
                fid,
                ver,
                f"traversal {name!r} from and finish must differ (both {item['from']!r})",
            )


def _v(values) -> str:
    return " ".join(repr(float(v)) for v in values)


def yaw_quat(deg: float) -> list[float]:
    half = math.radians(deg) / 2
    return [math.cos(half), 0.0, 0.0, math.sin(half)]


# Only these keys may appear in a realization; anything else is UNSUPPORTED.
EXTENSION_KEYS = {
    "": {"world_id", "world_version", "world_format", "note", "option", "contact", "probe"},
    "option": {"timestep", "integrator", "gravity", "cone"},
    "contact": {"solref", "solimp", "friction", "condim", "margin"},
    "probe": {"radius", "density", "friction", "drive", "kv", "force_limit", "max_speed"},
}


def check_extension(extension: dict, world_id: str, version_: str) -> None:
    """Reject unknown realization keys and any setting that would move a collision boundary."""
    for section, allowed in EXTENSION_KEYS.items():
        block = extension if section == "" else extension.get(section)
        if not isinstance(block, dict):
            raise Unsupported(world_id, version_, f"extension section '{section}' missing")
        for key in sorted(set(block) - allowed):
            where = f"{section}.{key}" if section else key
            raise Unsupported(world_id, version_, f"extension key '{where}'")
    for key, (want, read) in PINNED.items():
        have = read(extension)
        if have != want:
            raise Unsupported(
                world_id, version_, f"extension {key} = {have!r} contradicts the pinned {want!r}"
            )
    if extension["contact"]["margin"] != 0:
        raise Unsupported(
            world_id,
            version_,
            f"extension contact.margin {extension['contact']['margin']} (must be 0; "
            "a margin moves the collision boundary)",
        )


def to_mjcf(
    world: dict,
    *,
    world_id: str,
    world_version: str,
    sha256: str,
    realization: dict | None = None,
    probe: bool = False,
) -> str:
    """Translate the caller's world spec to MJCF through its declared realization.

    ``world`` is the parsed ``world.json``; ``sha256`` is the digest of the bytes the
    caller parsed and is recorded in the model as custom text ``livingproof:world``.
    It is the caller's claim: only its shape is checked here, never that it matches ``world``.
    ``realization`` defaults to the one that declares ``world_id`` and
    ``world_version``; a ``livingproof-world/0.4`` spec with no shipped realization
    builds through the generic default realization (see ``resolve_realization``).
    A spec that does not match is refused before any model is
    built. Geometry is copied verbatim; places become sites.
    """
    if not isinstance(sha256, str) or SHA256.fullmatch(sha256) is None:
        raise ValueError(f"sha256 must be 64 lowercase hex characters, got {sha256!r}")
    if realization is None:
        realization = resolve_realization(world, world_id, world_version)
    require_match(world, realization, world_id=world_id, world_version=world_version)
    supported(world)
    extension = realization
    check_extension(extension, world["id"], world["content_version"])
    opt, con = extension["option"], extension["contact"]
    out = [
        f"<mujoco model={quoteattr(world['id'] + '-' + world['content_version'])}>",
        '  <compiler angle="radian" autolimits="true"/>',
        f'  <option timestep="{opt["timestep"]}" integrator="{opt["integrator"]}" '
        f'gravity="{_v(opt["gravity"])}" cone="{opt["cone"]}"/>',
        "  <default>",
        f'    <geom solref="{_v(con["solref"])}" solimp="{_v(con["solimp"])}" '
        f'friction="{_v(con["friction"])}" condim="{con["condim"]}" margin="{con["margin"]}"/>',
        '    <site group="4" rgba="1 0.5 0 0.6"/>',
        "  </default>",
        '  <visual><global offwidth="1280" offheight="960"/></visual>',
        "  <custom>",
        f'    <text name="livingproof:world" data={quoteattr(f"{world_id} {world_version} sha256:{sha256}")}/>',
        "  </custom>",
        "  <worldbody>",
        '    <light pos="0 0 6" dir="0 0 -1" directional="true"/>',
    ]
    # Walls are translucent (alpha 0.45, as before #389) so the screencast shows the robot
    # through them. Colour is visual only: it never changes collisions or the dynamics.
    colours = {
        "floor": "0.80 0.82 0.85 1",
        "wall": "0.55 0.60 0.70 0.45",
        "threshold": "0.85 0.65 0.20 1",
        "coaming": "0.85 0.45 0.15 1",
        "obstacle": "0.75 0.25 0.25 1",
        "step": "0.60 0.68 0.75 1",
        "ramp": "0.50 0.70 0.60 1",
    }
    for g in world["geometry"]:
        rgba = colours[g["role"]]
        if is_pitched_ramp(g):
            local_size, quat = pitched_ramp_box(g)
            half = [s / 2 for s in local_size]
            out.append(
                f'    <geom name={quoteattr(g["name"])} type="box" pos="{_v(g["centre"])}" '
                f'quat="{_v(quat)}" size="{_v(half)}" rgba="{rgba}"/>'
            )
        elif is_stepped_ramp(g):
            for step in stepped_ramp_steps(g):
                half = [s / 2 for s in step["size"]]
                out.append(
                    f'    <geom name={quoteattr(step["name"])} type="box" '
                    f'pos="{_v(step["centre"])}" size="{_v(half)}" rgba="{rgba}"/>'
                )
        else:
            half = [s / 2 for s in g["size"]]
            out.append(
                f'    <geom name={quoteattr(g["name"])} type="box" pos="{_v(g["centre"])}" '
                f'size="{_v(half)}" rgba="{rgba}"/>'
            )
    for p in world["places"]:
        n, t = p["name"], p["type"]
        if t == "segment":
            out.append(f'    <site name={quoteattr(n)} pos="{_v(p["reference"])}" size="0.03"/>')
            for i, pt in enumerate(p["points"]):
                out.append(f'    <site name={quoteattr(f"{n}/{i}")} pos="{_v(pt)}" size="0.02"/>')
        elif t == "region":
            centre = [
                (p["x"][0] + p["x"][1]) / 2,
                (p["y"][0] + p["y"][1]) / 2,
                float(p.get("z", 0.0)),
            ]
            half = [(p["x"][1] - p["x"][0]) / 2, (p["y"][1] - p["y"][0]) / 2, 0.001]
            out.append(
                f'    <site name={quoteattr(n)} type="box" pos="{_v(centre)}" size="{_v(half)}" '
                'rgba="0.1 0.6 0.5 0.25"/>'
            )
        elif t == "polyline":
            for i, pt in enumerate(p["points"]):
                out.append(f'    <site name={quoteattr(f"{n}/{i}")} pos="{_v(pt)}" size="0.02"/>')
        elif t == "pose":
            out.append(
                f'    <site name={quoteattr(n)} type="box" pos="{_v(p["position"])}" '
                f'quat="{_v(yaw_quat(p["yaw_deg"]))}" size="0.12 0.03 0.005" rgba="0.1 0.3 0.9 0.8"/>'
            )
    if probe:
        pr = extension["probe"]
        out += [
            f'    <body name="probe" pos="0 0 {start_z()!r}">',
            '      <joint name="probe-x" type="slide" axis="1 0 0"/>',
            '      <joint name="probe-y" type="slide" axis="0 1 0"/>',
            '      <joint name="probe-z" type="slide" axis="0 0 1"/>',
            f'      <geom name="probe" type="sphere" size="{pr["radius"]}" density="{pr["density"]}" '
            f'friction="{_v(pr["friction"])}" priority="1" rgba="0.95 0.45 0.1 1"/>',
            "    </body>",
        ]
    out.append("  </worldbody>")
    if probe:
        pr = extension["probe"]
        out += [
            "  <actuator>",
            *(
                f'    <velocity name="drive-{a}" joint="probe-{a}" kv="{pr["kv"]}" '
                f'ctrlrange="{-pr["max_speed"]} {pr["max_speed"]}" '
                f'forcerange="{-pr["force_limit"]} {pr["force_limit"]}"/>'
                for a in "xy"
            ),
            "  </actuator>",
        ]
    out.append("</mujoco>")
    return "\n".join(out) + "\n"


def start_z() -> float:
    return START_Z


def compile_model(xml: str) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(xml)
