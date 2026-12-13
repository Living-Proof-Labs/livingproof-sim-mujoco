# SPDX-License-Identifier: Apache-2.0
"""livingproof-worlds v2.0.0 hallway-open 0.2.0 and hallway-corner 0.3.0 build from the caller.

Both documents add `boundaries` (the region a runner ends a trial at) to geometry the older
revisions already had. The simulator never ends a trial, so these tests check that the built
scene has the geometry the boundaries name, that the probe reaches those boundaries, and that a
malformed `boundaries` is refused with Unsupported.
"""

from __future__ import annotations

import copy

import mujoco
import pytest
from test_realization import TOL, _drive, _reset
from world_fixtures import PROVENANCE, declared, spec

from livingproof_sim_mujoco import realization
from livingproof_sim_mujoco.simulator import MujocoSimulator

OPEN = "hallway-open/0.2.0/world.json"
CORNER = "hallway-corner/0.3.0/world.json"
WORLDS = [OPEN, CORNER]
RADIUS = 0.1
SPEED = 0.25


def _model(name, probe=False):
    doc, digest = spec(name)
    xml = realization.to_mjcf(doc, **declared(doc, digest), probe=probe)
    return doc, realization.compile_model(xml)


def _edges(doc):
    """Each boundary edge as (name, kind, (x0, y0), (x1, y1))."""
    vertices = doc["boundaries"]["vertices"]
    return [
        (edge["name"], edge["kind"], tuple(vertices[i]), tuple(vertices[(i + 1) % len(vertices)]))
        for i, edge in enumerate(doc["boundaries"]["edges"])
    ]


def _boxes(model, doc, role):
    """Axis-aligned footprints (xmin, xmax, ymin, ymax) of the built geoms with this role."""
    out = []
    for item in doc["geometry"]:
        if item["role"] == role:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, item["name"])
            assert gid >= 0, item["name"]
            (x, y, _), (hx, hy, _) = model.geom_pos[gid], model.geom_size[gid]
            out.append((x - hx, x + hx, y - hy, y + hy))
    return out


def _on_face(box, point, tol=TOL):
    """Whether the point lies on a vertical face of the box, within the box's extent."""
    xmin, xmax, ymin, ymax = box
    x, y = point
    in_x, in_y = xmin - tol <= x <= xmax + tol, ymin - tol <= y <= ymax + tol
    return (in_y and any(abs(x - f) <= tol for f in (xmin, xmax))) or (
        in_x and any(abs(y - f) <= tol for f in (ymin, ymax))
    )


def _covers(boxes, start, end, samples=21):
    """Whether every sampled point along the edge lies on a face of some box (walls may abut)."""
    points = [
        (
            start[0] + (end[0] - start[0]) * i / (samples - 1),
            start[1] + (end[1] - start[1]) * i / (samples - 1),
        )
        for i in range(samples)
    ]
    return all(any(_on_face(box, point) for box in boxes) for point in points)


def _crosses(box, start, end):
    """Whether the box's interior is cut by the edge (its end points only touch do not count)."""
    xmin, xmax, ymin, ymax = box
    (x0, y0), (x1, y1) = start, end
    if x0 == x1:
        low, high = sorted((y0, y1))
        return xmin + TOL < x0 < xmax - TOL and min(high, ymax) - max(low, ymin) > TOL
    low, high = sorted((x0, x1))
    return ymin + TOL < y0 < ymax - TOL and min(high, xmax) - max(low, xmin) > TOL


@pytest.mark.parametrize("name", WORLDS)
def test_the_fixtures_are_the_v2_0_0_documents(name):
    entry = PROVENANCE["files"][name]
    assert (entry["tag"], entry["commit"]) == (
        "v2.0.0",
        "c8dc39c0855119acb9571772ed76d940c6829729",
    )
    doc, _ = spec(name)
    assert set(doc["boundaries"]) == {"vertices", "edges"}


@pytest.mark.parametrize("name", WORLDS)
def test_the_realization_builds_the_document_it_declares(name):
    doc, digest = spec(name)
    found = realization.load_realization(doc["id"], doc["content_version"])
    assert (found["world_id"], found["world_version"], found["world_format"]) == (
        doc["id"],
        doc["content_version"],
        doc["format"],
    )
    realization.supported(doc)
    _, model = _model(name)
    assert model.ngeom == len(doc["geometry"])
    for place in doc["places"]:
        site = place["name"] + ("/0" if place["type"] == "polyline" else "")
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site) >= 0, place["name"]


@pytest.mark.parametrize("name", WORLDS)
def test_every_wall_edge_lies_on_a_wall_face_and_every_floor_edge_on_open_floor(name):
    """The built scene has the geometry each boundary edge names."""
    doc, model = _model(name)
    walls, floors = _boxes(model, doc, "wall"), _boxes(model, doc, "floor")
    edges = _edges(doc)
    assert {kind for _, kind, *_ in edges} == {"wall", "floor-edge"}
    for edge_name, kind, start, end in edges:
        if kind == "wall":
            assert _covers(walls, start, end), edge_name
        else:
            assert _covers(floors, start, end), edge_name
            assert not any(_crosses(box, start, end) for box in walls), edge_name


def _reach(name, edge_name, axis, sign, kind):
    """Drive the probe from the world origin toward an edge; returns (position, contacts)."""
    doc, model = _model(name, probe=True)
    data = mujoco.MjData(model)
    _reset(model, data, settle=1.5)
    (_, _, start, end) = next(e for e in _edges(doc) if e[0] == edge_name)
    at = start[0] if axis == "x" else start[1]
    if kind == "wall":
        run = _drive(model, data, None, axis, 6.0, sign * SPEED)
    else:
        run = _drive(model, data, at - sign * 0.02, axis, 20.0, SPEED)
    index = 0 if axis == "x" else 1
    contacts = set().union(*(c for *_, c in run))
    return at, run[-1][index], contacts


@pytest.mark.parametrize(
    "name, edge, axis, sign",
    [
        (OPEN, "wall-left", "y", 1),
        (OPEN, "wall-right", "y", -1),
        (CORNER, "wall-outer-second", "x", 1),
        (CORNER, "wall-outer-first", "y", -1),
    ],
)
def test_the_probe_stops_at_a_wall_boundary(name, edge, axis, sign):
    at, position, contacts = _reach(name, edge, axis, sign, "wall")
    assert position + sign * RADIUS == pytest.approx(at, abs=TOL)
    assert edge in contacts


@pytest.mark.parametrize(
    "name, edge, axis, sign",
    [
        (OPEN, "exit", "x", 1),
        (OPEN, "entrance", "x", -1),
        (CORNER, "end-north", "y", 1),
        (CORNER, "end-west", "x", -1),
    ],
)
def test_the_probe_reaches_a_floor_edge_boundary_touching_only_the_floor(name, edge, axis, sign):
    at, position, contacts = _reach(name, edge, axis, sign, "floor-edge")
    assert position == pytest.approx(at - sign * 0.02, abs=TOL)
    assert contacts <= {"floor", "floor-first", "floor-second"}


@pytest.mark.parametrize("name", WORLDS)
def test_setup_builds_the_world_and_a_trial_runs(name):
    doc, digest = spec(name)
    sim = MujocoSimulator()
    sim.setup({"trial": "bounded", "robot": None, "world": {"spec": doc, "sha256": digest}})
    assert len(sim.run({"steps": 3})) == 4
    sim.stop()


@pytest.mark.parametrize("name", WORLDS)
@pytest.mark.parametrize(
    "edit",
    [
        lambda b: b.update(vertices=b["vertices"][:2]),
        lambda b: b["vertices"].__setitem__(0, [0.0]),
        lambda b: b["vertices"].__setitem__(0, [float("nan"), 0.0]),
        lambda b: b["edges"].pop(),
        lambda b: b["edges"][0].update(kind="ceiling"),
        lambda b: b["edges"][0].update(extra=1),
        lambda b: b.update(extra=1),
        lambda b: b.pop("edges"),
    ],
)
def test_a_malformed_boundaries_is_unsupported_naming_the_world(name, edit):
    doc = copy.deepcopy(spec(name)[0])
    edit(doc["boundaries"])
    with pytest.raises(realization.Unsupported) as info:
        realization.supported(doc)
    assert (info.value.world_id, info.value.version) == (doc["id"], doc["content_version"])
    assert info.value.feature.startswith("boundaries")
