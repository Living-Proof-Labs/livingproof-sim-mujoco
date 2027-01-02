# SPDX-License-Identifier: Apache-2.0
"""Supported finish-line boundaries build matching MuJoCo geometry without adding obstacles."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import pytest
from world_fixtures import spec

from livingproof_sim_mujoco import realization
from livingproof_sim_mujoco.simulator import MujocoSimulator

WORLDS_250 = Path(__file__).resolve().parent / "fixtures" / "worlds-2.5.0"


def _old_corner():
    return copy.deepcopy(spec("hallway-corner/0.3.0/world.json")[0])


def _new_corner():
    return copy.deepcopy(spec("hallway-corner/0.4.0/world.json")[0])


def _old_open():
    return copy.deepcopy(spec("hallway-open/0.2.0/world.json")[0])


def _new_open():
    return copy.deepcopy(spec("hallway-open/0.9.0/world.json")[0])


def _world_04():
    return json.loads((WORLDS_250 / "hallway-open" / "0.8.0" / "world.json").read_text())


def _translate(document):
    digest = hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()
    xml = realization.to_mjcf(
        document,
        sha256=digest,
        world_id=document["id"],
        world_version=document["content_version"],
    )
    return ET.fromstring(xml), realization.compile_model(xml)


def _geom_extent(model, name, axis):
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert gid >= 0, name
    centre = float(model.geom_pos[gid][axis])
    half = float(model.geom_size[gid][axis])
    return centre - half, centre + half


def test_extended_corner_supports_both_finish_lines():
    old_xml, old_model = _translate(_old_corner())
    new_xml, new_model = _translate(_new_corner())

    assert _geom_extent(old_model, "floor-first", 0)[0] == pytest.approx(-3.0)
    assert _geom_extent(old_model, "floor-second", 1)[1] == pytest.approx(3.0)
    assert _geom_extent(new_model, "floor-first", 0)[0] == pytest.approx(-4.0)
    assert _geom_extent(new_model, "floor-second", 1)[1] == pytest.approx(4.0)

    def walls(root):
        return {
            g.attrib["name"]: ET.tostring(g)
            for g in root.findall("./worldbody/geom")
            if g.attrib["name"].startswith("wall-")
        }

    assert walls(new_xml) == walls(old_xml)
    assert {g.attrib["name"] for g in new_xml.findall("./worldbody/geom")} == {
        g.attrib["name"] for g in old_xml.findall("./worldbody/geom")
    }
    assert ET.tostring(new_xml.find("./option")) == ET.tostring(old_xml.find("./option"))


def test_extended_open_hallway_supports_finish_line():
    old_xml, old_model = _translate(_old_open())
    new_xml, new_model = _translate(_new_open())

    assert _geom_extent(old_model, "floor", 0) == pytest.approx((-3.0, 3.0))
    assert _geom_extent(new_model, "floor", 0) == pytest.approx((-3.0, 4.0))

    def walls(root):
        return {
            g.attrib["name"]: ET.tostring(g)
            for g in root.findall("./worldbody/geom")
            if g.attrib["name"].startswith("wall-")
        }

    assert walls(new_xml) == walls(old_xml)
    assert ET.tostring(new_xml.find("./option")) == ET.tostring(old_xml.find("./option"))


@pytest.mark.parametrize(
    "source, finish_edges",
    [
        ("old_corner", {"end-west", "end-north"}),
        ("new_corner", {"end-west", "end-north"}),
        ("old_open", {"exit"}),
        ("new_open", {"exit"}),
        ("world_04", {"exit"}),
    ],
)
def test_finish_line_is_metadata_and_unknown_boundaries_are_rejected(source, finish_edges):
    document = {
        "old_corner": _old_corner,
        "new_corner": _new_corner,
        "old_open": _old_open,
        "new_open": _new_open,
        "world_04": _world_04,
    }[source]()

    marked = copy.deepcopy(document)
    baseline = copy.deepcopy(document)
    for edge in marked["boundaries"]["edges"]:
        if edge["name"] in finish_edges:
            edge["kind"] = "finish-line"
    for edge in baseline["boundaries"]["edges"]:
        if edge["name"] in finish_edges:
            edge["kind"] = "floor-edge"

    def geometry(root):
        return [(g.attrib["name"], ET.tostring(g)) for g in root.findall("./worldbody/geom")]

    marked_xml, marked_model = _translate(marked)
    baseline_xml, baseline_model = _translate(baseline)
    assert geometry(marked_xml) == geometry(baseline_xml)
    assert marked_model.ngeom == baseline_model.ngeom

    marked["boundaries"]["edges"][0]["kind"] = "unknown-boundary"
    with pytest.raises(
        realization.Unsupported, match="boundaries edges\\[0\\] kind must be one of"
    ):
        _translate(marked)


@pytest.mark.parametrize(
    "fixture_name",
    ["hallway-corner/0.4.0/world.json", "hallway-open/0.9.0/world.json"],
)
def test_contract_0_6_shipped_worlds_set_up_and_step_in_simulator(fixture_name):
    document, digest = spec(fixture_name)
    sim = MujocoSimulator()
    sim.setup(
        {"trial": "finish-line", "robot": "probe", "world": {"spec": document, "sha256": digest}}
    )
    assert len(sim.run({"name": "probe", "steps": 3})) == 4
    sim.stop()
