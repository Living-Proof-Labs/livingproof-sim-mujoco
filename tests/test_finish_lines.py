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

WORLDS_250 = Path(__file__).resolve().parent / "fixtures" / "worlds-2.5.0"


def _old_corner():
    return copy.deepcopy(spec("hallway-corner/0.3.0/world.json")[0])


def _new_corner():
    document = _old_corner()
    document["content_version"] = "0.4.0"
    document["specification"]["document_revision"] = "0.6.0"
    document["specification"]["world_contract_revision"] = "0.6.0"
    geometry = {item["name"]: item for item in document["geometry"]}
    west, north = geometry["floor-first"], geometry["floor-second"]
    west["centre"][0] -= 0.5
    west["size"][0] += 1.0
    north["centre"][1] += 0.5
    north["size"][1] += 1.0
    for edge in document["boundaries"]["edges"]:
        if edge["name"] in {"end-west", "end-north"}:
            edge["kind"] = "finish-line"
    return document


def _world_04():
    return json.loads((WORLDS_250 / "hallway-open" / "0.8.0" / "world.json").read_text())


def _translate(document):
    digest = hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()
    kwargs = {}
    if document["format"] != "livingproof-world/0.4":
        kwargs["realization"] = realization.default_realization(
            document["id"],
            document["content_version"],
            world_format=document["format"],
        )
    xml = realization.to_mjcf(
        document,
        sha256=digest,
        world_id=document["id"],
        world_version=document["content_version"],
        **kwargs,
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


@pytest.mark.parametrize(
    "source, finish_edges",
    [
        ("old_corner", {"end-west", "end-north"}),
        ("new_corner", {"end-west", "end-north"}),
        ("world_04", {"exit"}),
    ],
)
def test_finish_line_is_metadata_and_unknown_boundaries_are_rejected(source, finish_edges):
    if source == "old_corner":
        document = _old_corner()
    elif source == "new_corner":
        document = _new_corner()
    else:
        document = _world_04()

    marked = copy.deepcopy(document)
    baseline = copy.deepcopy(document)
    for edge in marked["boundaries"]["edges"]:
        if edge["name"] in finish_edges:
            edge["kind"] = "finish-line"
    for edge in baseline["boundaries"]["edges"]:
        if edge["name"] in finish_edges:
            edge["kind"] = "floor-edge"

    def geometry(root):
        return [
            (
                g.attrib["name"],
                g.attrib.get("type"),
                g.attrib.get("pos"),
                g.attrib.get("size"),
                g.attrib.get("quat"),
            )
            for g in root.findall("./worldbody/geom")
        ]

    marked_xml, marked_model = _translate(marked)
    baseline_xml, baseline_model = _translate(baseline)
    assert geometry(marked_xml) == geometry(baseline_xml)
    assert marked_model.ngeom == baseline_model.ngeom

    marked["boundaries"]["edges"][0]["kind"] = "unknown-boundary"
    with pytest.raises(
        realization.Unsupported, match="boundaries edges\\[0\\] kind must be one of"
    ):
        _translate(marked)
