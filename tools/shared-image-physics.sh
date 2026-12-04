#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run the real MuJoCo physics, CLI shutdown and headless recording tests in the released shared
# Living Proof image, on whichever architecture this is. Same OSMesa rendering and scenario
# requirement as the media tests in Taskfile.runtime.yml. Run with tools/run-packaging.sh.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p artifacts/shared-image
python3 --version
uv sync --locked
MUJOCO_GL=osmesa REQUIRE_SCENARIO=1 uv run --no-sync pytest -v \
  tests/test_cli.py tests/test_media.py tests/test_media_binding.py tests/test_media_split.py \
  --junitxml=artifacts/shared-image/physics.xml
