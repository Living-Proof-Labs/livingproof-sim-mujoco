# SPDX-License-Identifier: Apache-2.0
"""Check an immutable release and stage only its original Python distributions."""

import argparse
from datetime import datetime, timedelta, timezone
from contextlib import closing
from email.parser import BytesParser
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tomllib
from urllib.error import HTTPError
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

from released_manual import validate_release

PROJECT = "livingproof-sim-mujoco"
STEM = "livingproof_sim_mujoco"
REPOSITORY = "Living-Proof-Labs/livingproof-sim-mujoco"
VERIFY_WORKFLOW = ".github/workflows/verify.yml"
MAX_METADATA_BYTES = 1024 * 1024
# Run-level statuses GitHub reports while a run still has jobs left. Between jobs (for example
# while deploy-docs waits on its environment) a sender reads queued, waiting, pending or
# requested rather than in_progress; the required jobs below decide, not the run status.
UNFINISHED_RUN_STATUSES = frozenset({"requested", "queued", "pending", "waiting", "in_progress"})
FINISHED_RUN_CONCLUSIONS = frozenset({"success", "failure"})


def handoff_jobs_match(response, run):
    """Allow a still-running sender only after its exact required jobs succeeded."""
    jobs = response.get("jobs", [])
    expected = response.get("release_run_id")
    status, conclusion = run.get("status"), run.get("conclusion")
    if (
        not isinstance(expected, int)
        or run.get("id") != expected
        or not (
            (status in UNFINISHED_RUN_STATUSES and conclusion is None)
            or (status == "completed" and conclusion in FINISHED_RUN_CONCLUSIONS)
        )
        or type(response.get("release_run_attempt")) is not int
        or response["release_run_attempt"] < 1
        or run.get("run_attempt") != response["release_run_attempt"]
    ):
        return False
    for name in (
        "verify",
        "verify (arm64)",
        "publish-tests",
        "assemble",
        "Repository verification gate",
    ):
        matches = [job for job in jobs if job.get("name") == name]
        if len(matches) != 1:
            return False
        job = matches[0]
        if (
            job.get("run_id") != expected
            or job.get("run_attempt") != run["run_attempt"]
            or job.get("head_sha") != run.get("head_sha")
            or job.get("status") != "completed"
            or job.get("conclusion") != "success"
        ):
            return False
    return True


def validate_verification_run(response, revision):
    for run in response["workflow_runs"]:
        if (
            run.get("path") == VERIFY_WORKFLOW
            and ("release_run_id" not in response or handoff_jobs_match(response, run))
            and (
                (run.get("status") == "completed" and run.get("conclusion") == "success")
                or handoff_jobs_match(response, run)
            )
            and run.get("event") == "push"
            and run.get("head_branch") == "main"
            and run.get("head_sha") == revision
            and (run.get("repository") or {}).get("full_name") == REPOSITORY
            and (run.get("head_repository") or {}).get("full_name") == REPOSITORY
        ):
            return
    raise ValueError(f"No successful verify.yml main push for {revision}")


def validate_handoff_freshness(record, verification, now=None):
    """No historical replay: this exact attempt must have just published the release."""
    now = now or datetime.now(timezone.utc)
    try:
        assemble = next(job for job in verification["jobs"] if job["name"] == "assemble")

        def stamp(value):
            result = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if result.tzinfo is None:
                raise ValueError("Missing timestamp timezone")
            return result

        published = stamp(record["published_at"])
        start, end = stamp(assemble["started_at"]), stamp(assemble["completed_at"])
        if not (now - timedelta(hours=24) <= start <= published <= end <= now):
            raise ValueError("Release is historical or outside this assembly attempt")
    except (KeyError, TypeError, StopIteration, AttributeError) as error:
        raise ValueError("Missing exact release freshness evidence") from error


def authenticated_assets(record, assets, version):
    names = (f"{STEM}-{version}-py3-none-any.whl", f"{STEM}-{version}.tar.gz")
    hashes = {}
    for name in (*names, "SHA256SUMS"):
        matches = [entry for entry in record["assets"] if entry.get("name") == name]
        if len(matches) != 1 or matches[0].get("state") != "uploaded":
            raise ValueError(f"Expected exactly one uploaded release asset: {name}")
        path = assets / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Expected regular downloaded asset: {name}")
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if matches[0].get("digest") != f"sha256:{digest}":
            raise ValueError(f"Release API digest mismatch: {name}")
        hashes[name] = digest

    lines = (assets / "SHA256SUMS").read_text().splitlines()
    checksums = {}
    for line in lines:
        match = re.fullmatch(r"([0-9a-f]{64}) [ *]([^/]+)", line)
        if not match or match[2] in checksums:
            raise ValueError("Malformed or duplicate entry in SHA256SUMS")
        checksums[match[2]] = match[1]
    for name in names:
        if checksums.get(name) != hashes[name]:
            raise ValueError(f"Published checksum mismatch: {name}")
    return tuple(assets / name for name in names)


def requires(metadata_bytes, version):
    metadata = BytesParser().parsebytes(metadata_bytes, headersonly=True)
    if (
        metadata.defects
        or len(metadata.get_all("Name", [])) != 1
        or len(metadata.get_all("Version", [])) != 1
    ):
        raise ValueError("Expected one distribution name and version in valid metadata")
    if canonicalize_name(metadata["Name"]) != PROJECT or metadata["Version"] != version:
        raise ValueError(f"Expected distribution metadata for {PROJECT} {version}")
    return {Requirement(item) for item in metadata.get_all("Requires-Dist", [])}


def read_sdist_member(sdist, name):
    matches = [member for member in sdist.getmembers() if member.name == name]
    if len(matches) != 1 or not matches[0].isfile() or matches[0].size > MAX_METADATA_BYTES:
        raise ValueError(f"Expected a unique regular metadata entry: {name}")
    with closing(sdist.extractfile(matches[0])) as handle:
        return handle.read()


def read_wheel_member(wheel, name):
    entries = [entry for entry in wheel.infolist() if entry.filename == name]
    if len(entries) != 1 or entries[0].file_size > MAX_METADATA_BYTES:
        raise ValueError(f"Expected a unique small wheel metadata entry: {name}")
    return wheel.read(entries[0])


def validate_build_provenance(data, version, revision, label):
    provenance = json.loads(data)
    identity = provenance["identity"]
    if (
        provenance.get("format_version") != 1
        or provenance.get("distribution") != PROJECT
        or provenance.get("package_version") != version
        or identity.get("format_version") != 1
        or identity.get("base_version") != version
        or identity.get("commit") != revision
        or identity.get("history") != "tagged"
        or identity.get("state") != "clean"
        or type(identity.get("distance")) is not int
        or identity["distance"] != 0
    ):
        raise ValueError(f"{label} build provenance does not match the clean tagged release")


def distribution_requirements(wheel, sdist, version, revision):
    build_provenance = f"{STEM}/_build_provenance.json"
    wheel_name = f"{STEM}-{version}.dist-info/METADATA"
    with ZipFile(wheel) as archive:
        validate_build_provenance(
            read_wheel_member(archive, build_provenance), version, revision, "Wheel"
        )
        wheel_requires = requires(read_wheel_member(archive, wheel_name), version)

    with tarfile.open(sdist, "r:gz") as archive:
        prefix = f"{STEM}-{version}"
        validate_build_provenance(
            read_sdist_member(archive, f"{prefix}/src/{build_provenance}"),
            version,
            revision,
            "Source distribution",
        )
        sdist_requires = requires(read_sdist_member(archive, f"{prefix}/PKG-INFO"), version)
        source = tomllib.loads(read_sdist_member(archive, f"{prefix}/pyproject.toml").decode())

    if wheel_requires != sdist_requires:
        raise ValueError("Wheel and source metadata requirements disagree")
    project = source["project"]
    declared = [*project.get("dependencies", []), *source["build-system"]["requires"]]
    for extra in project.get("optional-dependencies", {}).values():
        declared.extend(extra)
    return wheel_requires | {Requirement(item) for item in declared}


def public_versions(name):
    with urlopen(f"https://pypi.org/pypi/{name}/json", timeout=10) as response:
        return {
            Version(version)
            for version, files in json.load(response)["releases"].items()
            if any(not file["yanked"] for file in files)
        }


def validate_dependencies(requirements, lookup=public_versions):
    ordered = sorted(requirements, key=str)
    direct = sorted({canonicalize_name(item.name) for item in ordered if item.url})
    if direct:
        raise ValueError("Direct URLs are not eligible for PyPI: " + ", ".join(direct))
    names = {}
    failures = []
    for requirement in ordered:
        name = canonicalize_name(requirement.name)
        if name not in names:
            try:
                names[name] = lookup(name)
            except HTTPError as error:
                if error.code != 404:
                    raise
                names[name] = set()
        if not any(requirement.specifier.contains(version) for version in names[name]):
            failures.append(f"{name}: no matching non-yanked distribution on public PyPI")
    if failures:
        raise ValueError("Ineligible dependencies:\n- " + "\n- ".join(sorted(set(failures))))


def validate_source_enrollment(root, revision):
    """Only an immutable source tree already enrolling the receiver may publish."""
    try:
        entry = subprocess.check_output(
            [
                "git",
                "-C",
                str(root),
                "ls-tree",
                revision,
                "--",
                ".github/workflows/publish-pypi.yml",
            ],
            text=True,
        ).strip()
    except subprocess.CalledProcessError as error:
        raise ValueError("Cannot authenticate release source enrollment") from error
    if not re.fullmatch(r"100644 blob [0-9a-f]{40}\t\.github/workflows/publish-pypi\.yml", entry):
        raise ValueError("Release source predates PyPI receiver enrollment")


def prepare(record, verification, root, assets, output, tag, revision, lookup=public_versions):
    validate_source_enrollment(root, revision)
    version = tag.removeprefix("v")
    validate_release(record, version, tag, revision, root)
    validate_verification_run(verification, revision)
    if "release_run_id" in verification:
        validate_handoff_freshness(record, verification)
    wheel, sdist = authenticated_assets(record, assets, version)
    validate_dependencies(distribution_requirements(wheel, sdist, version, revision), lookup)
    output.mkdir()
    for asset in (wheel, sdist):
        shutil.copyfile(asset, output / asset.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "release_record",
        "verification_runs",
        "release_checkout",
        "download_dir",
        "output_dir",
    ):
        parser.add_argument(name, type=Path)
    parser.add_argument("tag")
    parser.add_argument("revision")
    args = parser.parse_args()
    try:
        prepare(
            json.loads(args.release_record.read_text()),
            json.loads(args.verification_runs.read_text()),
            args.release_checkout,
            args.download_dir,
            args.output_dir,
            args.tag,
            args.revision,
        )
    except (
        AttributeError,
        BadZipFile,
        KeyError,
        OSError,
        TypeError,
        ValueError,
        tarfile.TarError,
    ) as error:
        parser.exit(1, f"Cannot stage {args.tag}: {error}\n")


if __name__ == "__main__":
    main()
