# SPDX-License-Identifier: Apache-2.0
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "release_boundary", ROOT / "tools/release_boundary.py"
)
boundary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(boundary)


def test_classify_retains_normal_release_handling():
    result = boundary.classify()
    assert result["release_needed"] is True
    assert len(result["head"]) == 40
