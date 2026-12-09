# SPDX-License-Identifier: Apache-2.0
"""Generic scene helpers.

``add_world`` adds a world's walls as visual-only boxes (contype 0, conaffinity 0,
so they create no contact solver pairs; wall clearance is measured geometrically)
and its named places as sites, read back with ``place_pose`` from the compiled model.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

PLACE = "place:"

__all__ = [
    "PLACE",
    "add_world",
    "place_pose",
]


def add_world(spec: mujoco.MjSpec, world: dict) -> list[str]:
    """Add the world's walls (visual only) and places (sites); return the wall names."""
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
