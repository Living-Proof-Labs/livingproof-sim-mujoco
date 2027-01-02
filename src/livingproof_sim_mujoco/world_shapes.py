# SPDX-License-Identifier: Apache-2.0
"""Hand shape checks for a caller's world spec.

The verifier validates the spec against the livingproof-worlds schema before
passing it. These checks are what translation itself needs: a field is the
right type, numbers are finite, a box size is positive, a segment has exactly
two points and a polyline has at least two.
"""

from __future__ import annotations

import math
from typing import Any


class WorldShapeError(ValueError):
    """A world field is present but the wrong type, shape, or length."""


def require_object(value: Any, label: str) -> dict:
    if not isinstance(value, dict):
        raise WorldShapeError(f"{label} must be an object")
    return value


def require_string(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise WorldShapeError(f"{label} must be a string")
    return value


def require_non_empty_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise WorldShapeError(f"{label} must be a non-empty string")
    return value


def require_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WorldShapeError(f"{label} must be a number")
    if not math.isfinite(value):
        raise WorldShapeError(f"{label} must be a finite number")
    return float(value)


def require_interval(value: Any, label: str) -> tuple[float, float]:
    """A list of 2 finite numbers with value[0] < value[1]."""
    if not isinstance(value, list) or len(value) != 2:
        raise WorldShapeError(f"{label} must be a list of 2 numbers")
    lo = require_number(value[0], f"{label}[0]")
    hi = require_number(value[1], f"{label}[1]")
    if lo >= hi:
        raise WorldShapeError(f"{label} must be strictly increasing")
    return lo, hi


def vector3(value: Any, label: str, *, positive: bool = False) -> list[float]:
    """A list of exactly three finite numbers, optionally all positive."""
    if not isinstance(value, list) or len(value) != 3:
        raise WorldShapeError(f"{label} must be a list of 3 numbers")
    numbers = [require_number(item, f"{label}[{index}]") for index, item in enumerate(value)]
    if positive:
        for index, number in enumerate(numbers):
            if number <= 0:
                raise WorldShapeError(f"{label}[{index}] must be a positive number")
    return numbers


def points3(
    value: Any,
    label: str,
    *,
    count: int | None = None,
    minimum: int | None = None,
) -> list[list[float]]:
    """A list of 3-number lists, optionally of an exact or minimum length."""
    if not isinstance(value, list):
        raise WorldShapeError(f"{label} must be a list")
    if count is not None and len(value) != count:
        raise WorldShapeError(f"{label} must have exactly {count} points")
    if minimum is not None and len(value) < minimum:
        raise WorldShapeError(f"{label} must have at least {minimum} points")
    return [vector3(item, f"{label}[{index}]") for index, item in enumerate(value)]


def require_geometry_item(item: Any, *, keys: set[str], label: str) -> dict:
    """An object with the required geometry keys, string name/type, and 3-number centre/size."""
    obj = require_object(item, label)
    absent = [key for key in sorted(keys) if key not in obj]
    if absent:
        raise WorldShapeError(f"{label} has no {', '.join(repr(key) for key in absent)}")
    require_string(obj.get("name"), f"{label} name")
    require_string(obj.get("type"), f"{label} type")
    vector3(obj.get("centre"), f"{label} centre")
    vector3(obj.get("size"), f"{label} size", positive=True)
    return obj


def require_place_item(item: Any, label: str) -> dict:
    """An object; pose has a 3-number position and numeric yaw_deg; paths have 3-number points."""
    obj = require_object(item, label)
    typ = obj.get("type")
    if typ == "pose":
        vector3(obj.get("position"), f"{label} position")
        require_number(obj.get("yaw_deg"), f"{label} yaw_deg")
    elif typ == "segment":
        points3(obj.get("points"), f"{label} points", count=2)
    elif typ == "polyline":
        points3(obj.get("points"), f"{label} points", minimum=2)
    return obj


BOUNDARY_KINDS = ("wall", "floor-edge", "finish-line")


def require_boundaries(value: Any, label: str = "boundaries") -> dict:
    """The trial region: at least 3 floor-plane vertices and one named edge of a known kind each."""
    obj = require_object(value, label)
    for key in sorted(set(obj) - {"vertices", "edges"}):
        raise WorldShapeError(f"{label} has an unknown field {key!r}")
    for key in ("vertices", "edges"):
        if not isinstance(obj.get(key), list):
            raise WorldShapeError(f"{label} {key} must be a list")
    vertices, edges = obj["vertices"], obj["edges"]
    if len(vertices) < 3:
        raise WorldShapeError(f"{label} vertices must have at least 3 points")
    for index, vertex in enumerate(vertices):
        if not isinstance(vertex, list) or len(vertex) != 2:
            raise WorldShapeError(f"{label} vertices[{index}] must be a list of 2 numbers")
        for axis, number in enumerate(vertex):
            require_number(number, f"{label} vertices[{index}][{axis}]")
    if len(edges) != len(vertices):
        raise WorldShapeError(f"{label} must have one edge per vertex")
    for index, edge in enumerate(edges):
        item = require_object(edge, f"{label} edges[{index}]")
        for key in sorted(set(item) - {"name", "kind"}):
            raise WorldShapeError(f"{label} edges[{index}] has an unknown field {key!r}")
        require_string(item.get("name"), f"{label} edges[{index}] name")
        if item.get("kind") not in BOUNDARY_KINDS:
            raise WorldShapeError(f"{label} edges[{index}] kind must be one of {BOUNDARY_KINDS}")
    return obj


def require_unique_names(world: dict) -> None:
    """Refuse a repeated geometry or place name, naming the duplicate."""
    for field in ("geometry", "places"):
        items = world.get(field)
        if not isinstance(items, list):
            continue
        seen: set[str] = set()
        for item in items:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            if not isinstance(name, str):
                continue
            if name in seen:
                raise WorldShapeError(f"duplicate {field} name {name!r}")
            seen.add(name)
