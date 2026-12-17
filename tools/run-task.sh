#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# The development image marks its prepared toolchain explicitly; do not infer
# it from Docker availability (a misconfigured host should still fail clearly).
set -euo pipefail
if [[ ${LIVINGPROOF_TOOLING:-} == 1 ]]; then
  exec task -t Taskfile.runtime.yml "$@"
fi
if ! command -v docker >/dev/null; then
  echo 'Host tasks require Docker. Inside an already prepared environment use: task -t Taskfile.runtime.yml setup (then verify).' >&2
  exit 1
fi
if [[ $1 == test:docs || $1 == test:preview ]]; then
  docker compose run --rm browser task -t Taskfile.runtime.yml browser:setup
  exec docker compose run --rm browser task -t Taskfile.runtime.yml "$@"
fi
exec docker compose run --rm tooling task -t Taskfile.runtime.yml "$@"
