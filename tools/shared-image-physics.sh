#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run the real MuJoCo physics and CLI shutdown tests in the released shared
# Living Proof image, on whichever architecture this is. Run with tools/run-packaging.sh.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p artifacts/shared-image
python3 --version
uv sync --locked
MUJOCO_GL=osmesa uv run --no-sync pytest -v \
  tests/test_cli.py \
  --junitxml=artifacts/shared-image/physics.xml
