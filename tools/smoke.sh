#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
mkdir -p artifacts
if [[ ${1:-python} == debian ]]; then
    # This lane is strict locally. CI alone decides that its failure is optional.
    evidence=artifacts/debian
    mkdir -p "$evidence"
    rm -f "$evidence/candidate.sha256"
    shopt -s nullglob
    candidates=(dist/debian-candidate/*.deb)
    [[ ${#candidates[@]} == 1 && -f ${candidates[0]} && ! -L ${candidates[0]} ]]
    before=$(sha256sum -- "${candidates[0]}")
    debian_image="debian:12-slim@sha256:e67eeead736ff7bbe258ef088bff683635c561b1fcfefad0806c1df4ab49ce0e"
    deb_name=$(basename "${candidates[0]}")
    installer=$(docker create -v "$PWD/dist/debian-candidate:/packages:ro" -v "$PWD/tools/apt-install.sh:/apt-install.sh:ro" "$debian_image" sh -ec 'sh /apt-install.sh --no-install-recommends "/packages/$1" python3-pytest' sh "$deb_name")
    trap 'docker rm -f "$installer" >/dev/null 2>&1 || true' EXIT
    docker start -a "$installer"
    docker commit "$installer" livingproof-sim-mujoco-debian-test >/dev/null
    docker rm -f "$installer" >/dev/null
    trap - EXIT
    docker run --rm --network none --user 65532:65532 -w /tmp livingproof-sim-mujoco-debian-test livingproof-sim-mujoco --steps 100 > "$evidence/physics.json"
    python_check='import json,sys; d=json.load(open(sys.argv[1])); assert d["steps"]==100 and d["final_qpos"][2]<d["initial_qpos"][2]; assert d["identity"]["provenance"]=="recorded-build"'
    docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD/$evidence:/evidence:ro" -w /tmp livingproof-sim-mujoco-debian-test python3 -c "$python_check" /evidence/physics.json
    docker run --rm --network none -v "$PWD/tests/test_cli.py:/tests/test_cli.py:ro" -v "$PWD/$evidence:/reports" --user "$(id -u):$(id -g)" -e INSTALLED_PRODUCT=1 -e PYTHONPATH=/usr/lib/livingproof-sim-mujoco -w /tmp livingproof-sim-mujoco-debian-test python3 -m pytest /tests/test_cli.py -p no:cacheprovider --junitxml=/reports/tests.xml
    [[ "$before" == "$(sha256sum -- "${candidates[0]}")" ]]
    printf '%s\n' "$before" > "$evidence/candidate.sha256"
    exit 0
fi
[[ ${1:-python} == python ]]
# Python wheel install has no access to the source checkout or network.
python_image="python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64"
docker run --rm --network none -v "$PWD/dist/wheelhouse:/w:ro" -w /tmp "$python_image" sh -ec 'pip install --no-index --no-deps /w/*.whl >/dev/null && python -c "$1"' sh 'import json,subprocess; d=json.loads(subprocess.check_output(["livingproof-sim-mujoco","--steps","100"])); assert d["steps"]==100 and d["final_qpos"][2]<d["initial_qpos"][2]; assert d["identity"]["provenance"]=="recorded-build"; print(json.dumps(d))' > artifacts/runtime.json
# Verify that Docker stop reaches the command running as PID 1.
cid=$(docker run -d --network none -v "$PWD/dist/wheelhouse:/w:ro" -w /tmp "$python_image" sh -ec 'pip install --no-index --no-deps /w/*.whl >/dev/null && exec livingproof-sim-mujoco --steps 1000000000 --timeout 30')
trap 'docker rm -f "$cid" >/dev/null 2>&1 || true' EXIT
for attempt in {1..300}; do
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
docker run --rm --network none -v "$PWD/dist/wheelhouse:/w:ro" -v "$PWD/dist/test-wheelhouse:/tw:ro" -v "$PWD/tests/test_cli.py:/tests/test_cli.py:ro" -v "$PWD/artifacts:/reports" -e INSTALLED_PRODUCT=1 -w /tmp "$python_image" sh -ec 'pip install --no-index --no-deps /w/*.whl >/dev/null && pip install --no-index --no-deps /tw/*.whl >/dev/null && python -m pytest /tests/test_cli.py -p no:cacheprovider --junitxml=/reports/installed.xml && chown "$1" /reports/installed.xml' sh "$(id -u):$(id -g)"
