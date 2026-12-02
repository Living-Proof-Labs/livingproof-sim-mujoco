# SPDX-License-Identifier: Apache-2.0
import hashlib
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


def test_receiver_only_prepares_on_bot_dispatched_protected_main():
    import yaml

    root = TOOLS.parent
    workflow = yaml.load(
        (root / ".github/workflows/publish-pypi.yml").read_text(), Loader=yaml.BaseLoader
    )
    assert set(workflow["on"]) == {"workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read", "actions": "read"}
    assert set(workflow["on"]["workflow_dispatch"]["inputs"]) == {"tag"}
    assert set(workflow["jobs"]) == {"prepare"}
    job = workflow["jobs"]["prepare"]
    for guard in ("github.ref_protected", "refs/heads/main", "github-actions[bot]"):
        assert guard in job["if"]
    assert "environment" not in job
    actions = [step["uses"] for step in job["steps"] if "uses" in step]
    assert len(actions) == 1 and actions[0].startswith("actions/checkout@")
    command = next(step["run"] for step in job["steps"] if "run" in step)
    assert 'git merge-base --is-ancestor "$revision" HEAD' in command
    assert "tools/prepare_pypi.py" in command
    assert "actions/workflows/verify.yml/runs" in command
    assert '-f branch=main -f event=push -f status=success -f head_sha="$revision"' in command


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
