# SPDX-License-Identifier: Apache-2.0
"""World specs for tests, copied from livingproof-worlds releases (see fixtures/worlds/PROVENANCE.json).

Tests pass these to the simulator the way the verifier will: the parsed ``world.json``
with its sha256, world id and content version. Nothing under ``src/`` reads them.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

WORLDS = Path(__file__).resolve().parent / "fixtures" / "worlds"
PROVENANCE = json.loads((WORLDS / "PROVENANCE.json").read_text())


def spec(name: str) -> tuple[dict, str]:
    """``(world, sha256)`` for a fixture, after checking the digest PROVENANCE.json records."""
    raw = (WORLDS / name).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == PROVENANCE["files"][name]["sha256"], name
    return json.loads(raw), digest


def declared(world: dict, digest: str) -> dict:
    """The keyword arguments a caller passes with the spec."""
    return {"world_id": world["id"], "world_version": world["content_version"], "sha256": digest}
