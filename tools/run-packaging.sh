#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Usage: tools/run-packaging.sh COMMAND [ARGUMENT...]
# Run a command in the released shared Living Proof image (compose service "packaging"), as the
# checkout owner, with the checkout mounted at /workspace/mujoco.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export LOCAL_UID=${LOCAL_UID:-$(id -u)} LOCAL_GID=${LOCAL_GID:-$(id -g)}
# The runner's temporary directory is mounted at the same path, so archives staged there can be
# checked by their absolute paths.
tmp=$(realpath "${RUNNER_TEMP:-${TMPDIR:-/tmp}}")
exec docker compose run --rm --no-TTY -v "$tmp:$tmp" packaging "$@"
