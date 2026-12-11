# SPDX-License-Identifier: Apache-2.0
"""Importing the package must not change process-wide CPU dispatch."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DISPATCH = ("MKL_ENABLE_INSTRUCTIONS", "ATEN_CPU_CAPABILITY")

UNSET = """
import os
import livingproof_sim_mujoco

changed = [key for key in ("MKL_ENABLE_INSTRUCTIONS", "ATEN_CPU_CAPABILITY") if key in os.environ]
if changed:
    raise SystemExit("import set " + ",".join(changed))
"""

PRESERVE = """
import os
import livingproof_sim_mujoco

assert os.environ["MKL_ENABLE_INSTRUCTIONS"] == "AVX512"
assert os.environ["ATEN_CPU_CAPABILITY"] == "default"
"""

AFTER_TORCH = """
import importlib.util
import os
import sys
import types

os.environ["MKL_ENABLE_INSTRUCTIONS"] = "AVX512"
os.environ["ATEN_CPU_CAPABILITY"] = "default"
if importlib.util.find_spec("torch") is not None:
    import torch
else:
    sys.modules["torch"] = types.ModuleType("torch")
import livingproof_sim_mujoco
assert os.environ["MKL_ENABLE_INSTRUCTIONS"] == "AVX512"
assert os.environ["ATEN_CPU_CAPABILITY"] == "default"
"""


def _env() -> dict[str, str]:
    env = os.environ.copy()
    for key in DISPATCH:
        env.pop(key, None)
    src = str(ROOT / "src")
    previous = env.get("PYTHONPATH")
    env["PYTHONPATH"] = src if not previous else src + os.pathsep + previous
    return env


def _run(code: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_import_does_not_set_cpu_dispatch_variables():
    result = _run(UNSET, _env())
    assert result.returncode == 0, result.stderr


def test_import_preserves_existing_cpu_dispatch_settings():
    env = _env()
    env["MKL_ENABLE_INSTRUCTIONS"] = "AVX512"
    env["ATEN_CPU_CAPABILITY"] = "default"
    result = _run(PRESERVE, env)
    assert result.returncode == 0, result.stderr


def test_import_allows_torch_already_loaded_with_different_settings():
    env = _env()
    env["MKL_ENABLE_INSTRUCTIONS"] = "AVX512"
    env["ATEN_CPU_CAPABILITY"] = "default"
    result = _run(AFTER_TORCH, env)
    assert result.returncode == 0, result.stderr + result.stdout
