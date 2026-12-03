# SPDX-License-Identifier: Apache-2.0
import hashlib
from datetime import datetime, timedelta, timezone
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from urllib.error import HTTPError
from zipfile import ZipFile

from packaging.version import Version
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
try:
    from prepare_pypi import prepare, REPOSITORY, STEM
finally:
    sys.path.remove(str(TOOLS))

TAG = "v3.9.28"
VERSION = "3.9.28"
PREFIX = f"{STEM}-{VERSION}"


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "source"
    root.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    git("init", "-q")
    receiver = root / ".github/workflows/publish-pypi.yml"
    receiver.parent.mkdir(parents=True)
    receiver.write_text("# Benign fixture enrollment\n")
    git("add", ".github/workflows/publish-pypi.yml")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.com",
        "commit",
        "-qm",
        "Fixture",
        "--allow-empty",
    )
    git("tag", TAG)
    return root, git("rev-parse", "HEAD")


def main_verification(revision):
    return {
        "workflow_runs": [
            {
                "path": ".github/workflows/verify.yml",
                "status": "completed",
                "conclusion": "success",
                "event": "push",
                "head_branch": "main",
                "head_sha": revision,
                "repository": {"full_name": REPOSITORY},
                "head_repository": {"full_name": REPOSITORY},
            }
        ]
    }


def candidates(
    directory,
    revision,
    requires="specs>=2.2.0",
    build="hatchling==1.27.0",
    bad_provenance=None,
):
    directory.mkdir()
    wheel = directory / f"{PREFIX}-py3-none-any.whl"
    sdist = directory / f"{PREFIX}.tar.gz"
    metadata = (
        f"Metadata-Version: 2.4\nName: {STEM}\nVersion: {VERSION}\nRequires-Dist: {requires}\n"
    ).encode()

    def build_provenance(archive):
        record = {
            "format_version": 1,
            "distribution": "livingproof-sim-mujoco",
            "package_version": VERSION,
            "identity": {
                "format_version": 1,
                "base_version": VERSION,
                "commit": revision,
                "history": "tagged",
                "state": "clean",
                "distance": 0,
            },
        }
        if bad_provenance and archive == bad_provenance[0]:
            field, incorrect = bad_provenance[1:]
            (record if field in record else record["identity"])[field] = incorrect
        return json.dumps(record).encode()

    with ZipFile(wheel, "w") as archive:
        archive.writestr(f"{STEM}/_build_provenance.json", build_provenance("wheel"))
        archive.writestr(f"{PREFIX}.dist-info/METADATA", metadata)
    with tarfile.open(sdist, "w:gz") as archive:
        manifest = (
            f'[project]\ndependencies = ["{requires}"]\n[build-system]\nrequires = ["{build}"]\n'
        ).encode()
        for name, data in {
            "PKG-INFO": metadata,
            "pyproject.toml": manifest,
            f"src/{STEM}/_build_provenance.json": build_provenance("sdist"),
        }.items():
            info = tarfile.TarInfo(f"{PREFIX}/{name}")
            info.size = len(data)
            archive.addfile(info, BytesIO(data))

    def digest(file):
        return hashlib.sha256(file.read_bytes()).hexdigest()

    checksums = directory / "SHA256SUMS"
    checksums.write_text("".join(f"{digest(file)}  {file.name}\n" for file in [wheel, sdist]))
    assets = [
        {"name": file.name, "digest": f"sha256:{digest(file)}", "state": "uploaded"}
        for file in [wheel, sdist, checksums]
    ]
    return (
        {
            "tag_name": TAG,
            "draft": False,
            "prerelease": False,
            "immutable": True,
            "published_at": "2026-01-01",
            "assets": assets,
        },
        wheel,
        sdist,
    )


def test_only_authenticated_python_files_staged(tmp_path, checkout):
    root, revision = checkout
    assets, out = tmp_path / "assets", tmp_path / "out"
    record, wheel, sdist = candidates(assets, revision)
    (assets / "runtime-amd64.tar.gz").write_bytes(b"outside the staging set")
    versions = {"specs": {Version("2.2.0")}, "hatchling": {Version("1.27.0")}}
    prepare(
        record, main_verification(revision), root, assets, out, TAG, revision, versions.__getitem__
    )
    assert sorted(path.name for path in out.iterdir()) == sorted([wheel.name, sdist.name])
    for file in (wheel, sdist):
        assert (out / file.name).read_bytes() == file.read_bytes()


@pytest.mark.parametrize("failure", ["immutable", "wrong tag commit", "asset", "checksums"])
def test_release_and_asset_identity_fail_before_lookup(tmp_path, checkout, failure):
    root, revision = checkout
    assets, out = tmp_path / "assets", tmp_path / "out"
    record, wheel, _ = candidates(assets, revision)
    if failure == "immutable":
        record["immutable"] = False
    elif failure == "wrong tag commit":
        revision = "1" * 40
    elif failure == "asset":
        wheel.write_bytes(b"tampered")
    else:
        sums = assets / "SHA256SUMS"
        sums.write_text("0" * 64 + f"  {wheel.name}\n")
        record["assets"][2]["digest"] = f"sha256:{hashlib.sha256(sums.read_bytes()).hexdigest()}"
    with pytest.raises(ValueError):
        prepare(
            record,
            main_verification(revision),
            root,
            assets,
            out,
            TAG,
            revision,
            lambda name: pytest.fail(name),
        )
    assert not out.exists()


@pytest.mark.parametrize("direct", ["runtime", "build"])
def test_direct_references_fail_even_when_behind_a_marker(tmp_path, checkout, direct):
    root, revision = checkout
    assets, out = tmp_path / "assets", tmp_path / "out"
    url = "common @ https://example.invalid/common.whl ; python_version < '3.0'"
    overrides = {"requires" if direct == "runtime" else "build": url}
    record, _, _ = candidates(assets, revision, **overrides)
    with pytest.raises(ValueError, match="Direct URLs are not eligible for PyPI: common"):
        prepare(
            record,
            main_verification(revision),
            root,
            assets,
            out,
            TAG,
            revision,
            lambda name: pytest.fail(name),
        )
    assert not out.exists()


@pytest.mark.parametrize("missing", [True, False])
def test_missing_or_unsatisfiable_public_requirement_fails_before_staging(
    tmp_path, checkout, missing
):
    root, revision = checkout
    assets, out = tmp_path / "assets", tmp_path / "out"
    record, _, _ = candidates(assets, revision)

    def lookup(name):
        if name == "hatchling":
            return {Version("1.27.0")}
        if missing:
            raise HTTPError("https://pypi.org/pypi/specs/json", 404, "Not Found", {}, None)
        return {Version("2.1.0")}

    with pytest.raises(ValueError, match="specs: no matching non-yanked distribution"):
        prepare(record, main_verification(revision), root, assets, out, TAG, revision, lookup)
    assert not out.exists()


def test_automatic_handoff_keeps_publication_separate_from_required_checks():
    import yaml

    root = TOOLS.parent

    def load(name):
        return yaml.load((root / ".github/workflows" / name).read_text(), Loader=yaml.BaseLoader)

    workflow = load("publish-pypi.yml")
    assert set(workflow["on"]) == {"workflow_dispatch"}
    assert workflow["permissions"] == {}
    assert set(workflow["on"]["workflow_dispatch"]["inputs"]) == {
        "release_tag",
        "source_sha",
        "release_run_id",
        "release_run_attempt",
    }
    assert set(workflow["jobs"]) == {"prepare", "publish"}
    for job in workflow["jobs"].values():
        for guard in (
            "github.ref_protected",
            "refs/heads/main",
            "github-actions[bot]",
            "workflow_dispatch",
        ):
            assert guard in job["if"]
    prepare_job = workflow["jobs"]["prepare"]
    assert prepare_job["permissions"] == {"contents": "read", "actions": "read"}
    assert "environment" not in prepare_job
    publish = workflow["jobs"]["publish"]
    assert publish["environment"] == "pypi"
    assert publish["permissions"] == {"id-token": "write"}
    assert publish["steps"][-2]["uses"].startswith(
        "Living-Proof-Labs/collaboration-guidelines/.github/actions/verify-pypi@75fd9fa"
    )
    assert publish["steps"][-1]["uses"].startswith("pypa/gh-action-pypi-publish@7245906")
    verify = load("verify.yml")
    sender = verify["jobs"]["queue-pypi"]
    assert sender["needs"] == ["release", "assemble", "verification-gate"]
    assert sender["permissions"] == {"actions": "write", "contents": "read"}
    assert sender["continue-on-error"] == "true"
    assert "github.event_name == 'push'" in sender["if"]
    assert "queue-pypi" not in verify["jobs"]["verification-gate"]["needs"]
    assert workflow["run-name"].strip() == (
        "PyPI ${{ inputs.release_tag }} @ ${{ inputs.source_sha }} "
        "(${{ inputs.release_run_id }}:${{ inputs.release_run_attempt }})"
    )
    assert sender["steps"][0]["uses"] == (
        "Living-Proof-Labs/collaboration-guidelines/.github/actions/dispatch-pypi@"
        "61a505a45bce05f8b2ff05416040f26d46b27d00"
    )
    assert len(sender["steps"]) == 1
    assert sender["steps"][0]["with"] == {
        "tag": "${{ needs.release.outputs.git-tag }}",
        "source-sha": "${{ github.sha }}",
        "source-event": "push-attempt",
    }


def handoff(revision):
    record = main_verification(revision)
    run = record["workflow_runs"][0]
    run.update(id=42, run_attempt=2, status="in_progress", conclusion=None)
    record["release_run_id"] = 42
    record["release_run_attempt"] = 2
    record["jobs"] = [
        dict(
            name=name,
            run_id=42,
            run_attempt=2,
            head_sha=revision,
            status="completed",
            conclusion="success",
        )
        for name in (
            "verify",
            "verify (arm64)",
            "publish-tests",
            "assemble",
            "Repository verification gate",
        )
    ]
    return record


def test_exact_successful_jobs_allow_sender_to_finish_independently(checkout):
    from prepare_pypi import validate_verification_run

    _, revision = checkout
    validate_verification_run(handoff(revision), revision)


@pytest.mark.parametrize(
    "field,value",
    [
        ("run_id", 43),
        ("run_attempt", 1),
        ("head_sha", "f" * 40),
        ("status", "in_progress"),
        ("conclusion", "failure"),
    ],
)
def test_handoff_rejects_wrong_or_unfinished_release_attempt(checkout, field, value):
    from prepare_pypi import validate_verification_run

    _, revision = checkout
    record = handoff(revision)
    record["jobs"][3][field] = value
    with pytest.raises(ValueError):
        validate_verification_run(record, revision)


@pytest.mark.parametrize("mode", ["missing", "duplicate", "wrong-run"])
def test_handoff_requires_complete_unique_job_identity(checkout, mode):
    from prepare_pypi import validate_verification_run

    _, revision = checkout
    record = handoff(revision)
    if mode == "missing":
        record["jobs"].pop()
    elif mode == "duplicate":
        record["jobs"].append(record["jobs"][0])
    else:
        record["release_run_id"] = 43
    with pytest.raises(ValueError):
        validate_verification_run(record, revision)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("path", ".github/workflows/other.yml"),
        ("status", "in_progress"),
        ("conclusion", "failure"),
        ("event", "pull_request"),
        ("head_branch", "feature"),
        ("head_sha", "1" * 40),
        ("repository", {"full_name": "Fork/example"}),
        ("head_repository", {"full_name": "Fork/example"}),
    ],
)
def test_verification_must_match_exact_successful_main_push(tmp_path, checkout, field, bad):
    root, revision = checkout
    assets, out = tmp_path / "assets", tmp_path / "out"
    verification = main_verification(revision)
    verification["workflow_runs"][0][field] = bad
    record, _, _ = candidates(assets, revision)

    with pytest.raises(ValueError, match="No successful verify.yml main push"):
        prepare(record, verification, root, assets, out, TAG, revision, lambda n: pytest.fail(n))
    assert not out.exists()


@pytest.mark.parametrize("archive", ["wheel", "sdist"])
@pytest.mark.parametrize(
    "field,bad",
    [
        ("commit", "1" * 40),
        ("state", "dirty"),
        ("history", "after-tag"),
        ("package_version", "0.0.0"),
        ("base_version", "0.0.0"),
        ("distribution", "another-project"),
        ("distance", 1),
    ],
)
def test_both_authenticated_archives_must_bind_clean_tag(tmp_path, checkout, archive, field, bad):
    root, revision = checkout
    assets, out = tmp_path / "assets", tmp_path / "out"
    record, _, _ = candidates(assets, revision, bad_provenance=(archive, field, bad))

    with pytest.raises(
        ValueError, match="build provenance does not match the clean tagged release"
    ):
        prepare(
            record,
            main_verification(revision),
            root,
            assets,
            out,
            TAG,
            revision,
            lambda name: pytest.fail(name),
        )
    assert not out.exists()


def test_real_prepare_cli_stages_exact_benign_fixture_bytes(tmp_path, checkout, monkeypatch):
    import prepare_pypi

    root, revision = checkout
    assets, output = tmp_path / "assets", tmp_path / "candidate"
    release, wheel, sdist = candidates(assets, revision)
    record = tmp_path / "release.json"
    verification = tmp_path / "verification.json"
    record.write_text(json.dumps(release))
    proof = handoff(revision)
    now = datetime.now(timezone.utc)
    release["published_at"] = (now - timedelta(minutes=2)).isoformat()
    record.write_text(json.dumps(release))
    proof["jobs"][3].update(
        started_at=(now - timedelta(minutes=3)).isoformat(),
        completed_at=(now - timedelta(minutes=1)).isoformat(),
    )
    verification.write_text(json.dumps(proof))
    # Synthetic registry response only: no claim that these fixture projects were published.
    response = json.dumps(
        {"releases": {"2.2.0": [{"yanked": False}], "1.27.0": [{"yanked": False}]}}
    ).encode()
    monkeypatch.setattr(prepare_pypi, "urlopen", lambda *args, **kwargs: BytesIO(response))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_pypi.py",
            str(record),
            str(verification),
            str(root),
            str(assets),
            str(output),
            TAG,
            revision,
        ],
    )
    prepare_pypi.main()
    assert {p.name: p.read_bytes() for p in output.iterdir()} == {
        p.name: p.read_bytes() for p in (wheel, sdist)
    }


def test_completed_sender_cannot_bypass_exact_attempt_job_checks(checkout):
    from prepare_pypi import validate_verification_run

    _, revision = checkout
    record = handoff(revision)
    record["workflow_runs"][0].update(status="completed", conclusion="success")
    record["jobs"][3]["run_attempt"] = 1
    with pytest.raises(ValueError):
        validate_verification_run(record, revision)


@pytest.mark.parametrize("attempt", [None, 1, "2", 0])
def test_delayed_attempt_one_cannot_use_attempt_two(checkout, attempt):
    from prepare_pypi import validate_verification_run

    _, revision = checkout
    proof = handoff(revision)  # Authenticated API describes attempt 2.
    proof["release_run_attempt"] = attempt
    with pytest.raises(ValueError):
        validate_verification_run(proof, revision)


@pytest.mark.parametrize("mode", ["valid", "historical", "previous-assembly", "future", "missing"])
def test_bounded_release_freshness(mode):
    from prepare_pypi import validate_handoff_freshness

    now = datetime(2026, 12, 3, 12, tzinfo=timezone.utc)
    start = now - timedelta(minutes=3)
    end = now - timedelta(minutes=1)
    published = now - timedelta(minutes=2)
    if mode == "historical":
        start -= timedelta(days=2)
        end -= timedelta(days=2)
        published -= timedelta(days=2)
    elif mode == "previous-assembly":
        published -= timedelta(hours=1)
    elif mode == "future":
        end += timedelta(hours=1)
    proof = {
        "jobs": [
            {"name": "assemble", "started_at": start.isoformat(), "completed_at": end.isoformat()}
        ]
    }
    if mode == "missing":
        del proof["jobs"][0]["started_at"]
    record = {"published_at": published.isoformat()}
    if mode == "valid":
        validate_handoff_freshness(record, proof, now)
    else:
        with pytest.raises(ValueError):
            validate_handoff_freshness(record, proof, now)


def test_receiver_fetches_explicit_attempt_without_latest_run_fallback():
    import yaml

    workflow = yaml.load(
        (TOOLS.parent / ".github/workflows/publish-pypi.yml").read_text(), Loader=yaml.BaseLoader
    )
    attempt = workflow["on"]["workflow_dispatch"]["inputs"]["release_run_attempt"]
    assert attempt == {"required": "true", "type": "string"}
    command = next(step["run"] for step in workflow["jobs"]["prepare"]["steps"] if "run" in step)
    assert 'attempt="$RELEASE_RUN_ATTEMPT"' in command
    assert 'actions/runs/$RELEASE_RUN_ID/attempts/$attempt"' in command
    assert 'actions/runs/$RELEASE_RUN_ID"' not in command
    assert "'release_run_attempt': int(sys.argv[3])" in command


def test_enrollment_uses_immutable_source_not_current_worktree(checkout):
    from prepare_pypi import validate_source_enrollment

    root, revision = checkout
    validate_source_enrollment(root, revision)
    # A worktree file cannot enroll a historical commit that did not contain it.
    tree = subprocess.check_output(["git", "-C", str(root), "mktree"], input="", text=True).strip()
    old = subprocess.check_output(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.com",
            "commit-tree",
            tree,
        ],
        input="pre-enrollment",
        text=True,
    ).strip()
    with pytest.raises(ValueError, match="predates PyPI receiver enrollment"):
        validate_source_enrollment(root, old)
    assert (root / ".github/workflows/publish-pypi.yml").exists()


@pytest.mark.parametrize(
    "failed_required",
    [None, "verify", "verify (arm64)", "publish-tests", "assemble", "Repository verification gate"],
)
def test_pages_failure_does_not_replace_required_python_success(checkout, failed_required):
    from prepare_pypi import validate_verification_run

    _, revision = checkout
    proof = handoff(revision)
    proof["workflow_runs"][0].update(status="completed", conclusion="failure")
    proof["jobs"].append(
        dict(
            name="deploy-docs",
            run_id=42,
            run_attempt=2,
            head_sha=revision,
            status="completed",
            conclusion="failure",
        )
    )
    if failed_required:
        next(job for job in proof["jobs"] if job["name"] == failed_required)["conclusion"] = (
            "failure"
        )
        with pytest.raises(ValueError):
            validate_verification_run(proof, revision)
    else:
        validate_verification_run(proof, revision)


@pytest.mark.parametrize("conclusion", ["cancelled", "timed_out", "neutral"])
def test_cancelled_or_incomplete_sender_still_refuses(checkout, conclusion):
    from prepare_pypi import validate_verification_run

    _, revision = checkout
    proof = handoff(revision)
    proof["workflow_runs"][0].update(status="completed", conclusion=conclusion)
    with pytest.raises(ValueError):
        validate_verification_run(proof, revision)
