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

import json
import math
import re
from pathlib import Path
from xml.sax.saxutils import quoteattr

import mujoco
import numpy as np

from livingproof_sim_mujoco import world_shapes

REALIZATIONS = Path(__file__).parent / "realizations"
SHA256 = re.compile(r"^[0-9a-f]{64}$")
# Named places are compiled into a composed robot model as sites with this prefix.
PLACE = "place:"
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
# Format 0.2 ("Any layout") has the same keys as 0.1; every wall is still an
# axis-aligned box, so the same MJCF mapping applies.
# Format 0.3 keeps those keys and adds a `traversals` list of
# {name, from, start, route, finish} naming existing places. Geometry and
# places still map the same way; compose / add_world / initial_state expose
# the named start, route and finish places.
SUPPORTED_FORMATS = (SUPPORTED_FORMAT, "livingproof-world/0.2", "livingproof-world/0.3")
GEOMETRY_KEYS = {"name", "type", "role", "centre", "size"}
PLACE_KEYS = {
    "segment": {"name", "type", "points", "reference"},
    "region": {"name", "type", "x", "y"},
    "polyline": {"name", "type", "points"},
    "pose": {"name", "type", "position", "yaw_deg"},
}
TRAVERSAL_KEYS = {"name", "from", "start", "route", "finish"}
TRAVERSAL_PLACE_FIELDS = ("from", "start", "route", "finish")
WORLD_KEYS = {
    "format",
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


class Unsupported(Exception):
    """A declared feature has no MuJoCo mapping; never ignore it."""

    def __init__(self, world_id: str, version_: str, feature: str):
        self.world_id, self.version, self.feature = world_id, version_, feature
        super().__init__(f"UNSUPPORTED: {world_id} {version_}: {feature}")


class Mismatch(Exception):
    """The spec is not the one the realization declares, or not the one the caller named."""


def _identity(world_id, world_version, world_format) -> str:
    return f"id {world_id!r} version {world_version!r} format {world_format!r}"


def load_realization(world_id: str, world_version: str) -> dict:
    """The realization that declares ``world_id`` and ``world_version``; UNSUPPORTED otherwise."""
    known = []
    for path in sorted(REALIZATIONS.glob("*.mujoco.json")):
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


def supported(world: dict) -> None:
    """Raise Unsupported for the first declared feature this adapter cannot map."""
    fid, ver = world.get("id", "?"), world.get("content_version", "?")
    if world.get("format") not in SUPPORTED_FORMATS:
        raise Unsupported(fid, ver, f"world format {world.get('format')!r}")
    for key in sorted(set(world) - WORLD_KEYS):
        raise Unsupported(fid, ver, f"top-level field {key!r}")
    if world.get("units") != "m":
        raise Unsupported(fid, ver, f"units {world.get('units')!r}")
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
        if g.get("role") not in ("floor", "wall"):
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
    if world.get("format") == "livingproof-world/0.3":
        _supported_traversals(fid, ver, world)


def _supported_traversals(fid: str, ver: str, world: dict) -> None:
    """Refuse a 0.3 world whose traversals are missing, malformed, or name unknown places."""
    traversals = world.get("traversals")
    if not isinstance(traversals, list) or not traversals:
        raise Unsupported(fid, ver, "traversals must be a non-empty list")
    declared = {p.get("name") for p in world["places"] if isinstance(p, dict)}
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
            lambda value: world_shapes.require_string(value, "traversal name"),
        )
        for role in TRAVERSAL_PLACE_FIELDS:
            place = _shape(
                fid,
                ver,
                item[role],
                lambda value, r=role: world_shapes.require_string(value, f"traversal {r}"),
            )
            if place not in declared:
                raise Unsupported(fid, ver, f"traversal {name!r} {role} {place!r} is not a place")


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
    ``world_version``. A spec that does not match is refused before any model is
    built. Geometry is copied verbatim; places become sites.
    """
    if not isinstance(sha256, str) or SHA256.fullmatch(sha256) is None:
        raise ValueError(f"sha256 must be 64 lowercase hex characters, got {sha256!r}")
    if realization is None:
        realization = load_realization(world_id, world_version)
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
    colours = {"floor": "0.80 0.82 0.85 1", "wall": "0.45 0.50 0.58 1"}
    for g in world["geometry"]:
        half = [s / 2 for s in g["size"]]
        out.append(
            f'    <geom name={quoteattr(g["name"])} type="box" pos="{_v(g["centre"])}" '
            f'size="{_v(half)}" rgba="{colours[g["role"]]}"/>'
        )
    for p in world["places"]:
        n, t = p["name"], p["type"]
        if t == "segment":
            out.append(f'    <site name={quoteattr(n)} pos="{_v(p["reference"])}" size="0.03"/>')
            for i, pt in enumerate(p["points"]):
                out.append(f'    <site name={quoteattr(f"{n}/{i}")} pos="{_v(pt)}" size="0.02"/>')
        elif t == "region":
            centre = [(p["x"][0] + p["x"][1]) / 2, (p["y"][0] + p["y"][1]) / 2, 0.0]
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


def add_world(spec: mujoco.MjSpec, world: dict) -> list[str]:
    """Add the world's walls (visual only) and places (sites) to a robot spec; return wall names.

    Walls have contype 0 and conaffinity 0, so they create no contact solver pairs; wall
    clearance is measured geometrically. Places are sites named ``place:<name>``.
    """
    walls = []
    for geom in world["geometry"]:
        if geom["role"] != "wall":
            continue
        g = spec.worldbody.add_geom()
        g.name, g.type = geom["name"], mujoco.mjtGeom.mjGEOM_BOX
        g.size = [s / 2 for s in geom["size"]]
        g.pos = geom["centre"]
        g.contype = g.conaffinity = 0
        g.rgba = [0.55, 0.6, 0.7, 0.45]
        walls.append(geom["name"])
    for place in world["places"]:
        site = spec.worldbody.add_site()
        site.name = PLACE + place["name"]
        site.pos = place.get("position") or place.get("reference") or [0.0, 0.0, 0.0]
        yaw = math.radians(place.get("yaw_deg", 0.0))
        site.quat = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        site.size = [0.03, 0.03, 0.03]
        site.rgba = [0.1, 0.6, 0.2, 0.5]
    return walls


def place_pose(model: mujoco.MjModel, name: str) -> tuple[np.ndarray, float]:
    """Position and yaw of a named world place, read from the compiled model."""
    site = model.site(PLACE + name)
    w, _, _, z = model.site_quat[site.id]
    return model.site_pos[site.id].copy(), 2 * math.atan2(z, w)
