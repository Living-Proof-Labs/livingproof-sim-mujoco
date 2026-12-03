#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
mkdir -p artifacts
build=(docker build --build-arg HTTP_PROXY --build-arg HTTPS_PROXY --build-arg NO_PROXY --build-arg http_proxy --build-arg https_proxy --build-arg no_proxy)
if [ -n "${BUILD_CA_FILE:-}" ]; then build+=(--secret "id=ca,src=$BUILD_CA_FILE"); fi
if [[ ${1:-python} == debian ]]; then
    # This lane is strict locally. CI alone decides that its failure is optional.
    evidence=artifacts/debian
    mkdir -p "$evidence"
    rm -f "$evidence/candidate.sha256"
    shopt -s nullglob
    candidates=(dist/debian-candidate/*.deb)
    [[ ${#candidates[@]} == 1 && -f ${candidates[0]} && ! -L ${candidates[0]} ]]
    before=$(sha256sum -- "${candidates[0]}")
    "${build[@]}" -f tools/Dockerfile.debian -t livingproof-sim-mujoco-debian-test .
    docker run --rm --network none livingproof-sim-mujoco-debian-test --steps 100 > "$evidence/physics.json"
    python_check='import json,sys; d=json.load(open(sys.argv[1])); assert d["steps"]==100 and d["final_qpos"][2]<d["initial_qpos"][2]; assert d["identity"]["provenance"]=="recorded-build"'
    docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD/$evidence:/evidence:ro" --entrypoint python3 livingproof-sim-mujoco-debian-test -c "$python_check" /evidence/physics.json
    "${build[@]}" -f tools/Dockerfile.debian-test -t livingproof-sim-mujoco-debian-tests .
    docker run --rm --network none -v "$PWD/$evidence:/reports" --user "$(id -u):$(id -g)" livingproof-sim-mujoco-debian-tests --junitxml=/reports/tests.xml
    [[ "$before" == "$(sha256sum -- "${candidates[0]}")" ]]
    printf '%s\n' "$before" > "$evidence/candidate.sha256"
    exit 0
fi
[[ ${1:-python} == python ]]
bash tools/smoke-media.sh
# Python wheel install has no access to the source checkout or network.
runtime="livingproof-sim-mujoco:${VERSION:-0.0.0}"
"${build[@]}" --target runtime --build-arg VERSION="${VERSION:-0.0.0}" -t "$runtime" .
runtime_id=$(docker image inspect --format '{{.Id}}' "$runtime")
[[ $runtime_id =~ ^sha256:[0-9a-f]{64}$ ]]
printf '%s\n' "$runtime_id" > artifacts/runtime-image.id
docker run --rm --network none --entrypoint python "$runtime_id" -c 'import json,subprocess; d=json.loads(subprocess.check_output(["livingproof-sim-mujoco","--steps","100"])); assert d["steps"]==100 and d["final_qpos"][2]<d["initial_qpos"][2]; assert d["identity"]["provenance"]=="recorded-build"; print(json.dumps(d))' > artifacts/runtime.json
# Verify that Docker stop reaches the command running as PID 1.
cid=$(docker run -d --network none "$runtime_id" --steps 1000000000 --timeout 30)
trap 'docker rm -f "$cid" >/dev/null 2>&1 || true' EXIT
for attempt in {1..100}; do
    if docker logs "$cid" 2>&1 | grep -q 'model loaded'; then break; fi
    sleep 0.1
done
docker logs "$cid" 2>&1 | grep -q 'model loaded'
docker stop --time 3 "$cid" >/dev/null
test "$(docker wait "$cid")" = 143
docker logs "$cid" > artifacts/runtime-signal.json 2> artifacts/runtime-signal.log
docker rm "$cid" >/dev/null
trap - EXIT
# Full CLI tests against the installed wheel, without source checkout or network.
"${build[@]}" --target runtime-test -t livingproof-sim-mujoco-runtime-test .
docker run --rm --network none -v "$PWD/artifacts:/reports" --user "$(id -u):$(id -g)" livingproof-sim-mujoco-runtime-test --junitxml=/reports/installed.xml
