#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Usage: tools/check-archives.sh DISTRIBUTION_DIR [VERSION]
# Install the original wheel and source archive separately, each in a fresh environment from the
# public index, then check dependencies, that the imported package is the installed archive, and
# a real MuJoCo run of the installed command. Runs in the released shared Living Proof image
# (tools/run-packaging.sh) on each supported architecture.
set -euo pipefail
shopt -s nullglob
dist=$(realpath "$1")
version=${2:-}
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
archives=("$dist"/livingproof_sim_mujoco-*-py3-none-any.whl "$dist"/livingproof_sim_mujoco-*.tar.gz)
[[ ${#archives[@]} == 2 ]]
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
for archive in "${archives[@]}"; do
  environment=$(mktemp -d -p "$scratch")
  uv --no-config venv --python 3.12 --no-python-downloads "$environment"
  uv --no-config --no-cache pip install --python "$environment/bin/python" \
    --index-url https://pypi.org/simple "$archive"
  uv --no-config pip check --python "$environment/bin/python"
  (cd "$scratch"
   "$environment/bin/python" -I "$repo/tools/installed_archive.py"
   "$environment/bin/python" -I - "${version}" <<'PYTHON'
import json
import subprocess
import sys
from importlib.metadata import version as installed

expected = sys.argv[1]
assert not expected or installed("livingproof-sim-mujoco") == expected
result = json.loads(
    subprocess.check_output([sys.prefix + "/bin/livingproof-sim-mujoco", "--steps", "100"])
)
assert result["steps"] == 100 and result["final_qpos"][2] < result["initial_qpos"][2]
print("real MuJoCo run:", result["identity"]["provenance"], flush=True)
PYTHON
  )
done
