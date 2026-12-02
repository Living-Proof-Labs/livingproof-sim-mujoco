# SPDX-License-Identifier: Apache-2.0
"""Check an immutable release and stage only its original Python distributions."""

import argparse
from contextlib import closing
from email.parser import BytesParser
import hashlib
import json
from pathlib import Path
import re
import shutil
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
    if len(matches) != 1 or not matches[0].isfile() or matches[0].size > 1024 * 1024:
        raise ValueError(f"Expected a unique regular metadata entry: {name}")
    with closing(sdist.extractfile(matches[0])) as handle:
        return handle.read()


def distribution_requirements(wheel, sdist, version):
    wheel_name = f"{STEM}-{version}.dist-info/METADATA"
    with ZipFile(wheel) as archive:
        entries = [entry for entry in archive.infolist() if entry.filename == wheel_name]
        if len(entries) != 1 or entries[0].file_size > 1024 * 1024:
            raise ValueError("Expected one small wheel METADATA entry")
        wheel_requires = requires(archive.read(entries[0]), version)

    with tarfile.open(sdist, "r:gz") as archive:
        prefix = f"{STEM}-{version}"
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


def prepare(record, root, assets, output, tag, revision, lookup=public_versions):
    version = tag.removeprefix("v")
    validate_release(record, version, tag, revision, root)
    wheel, sdist = authenticated_assets(record, assets, version)
    validate_dependencies(distribution_requirements(wheel, sdist, version), lookup)
    output.mkdir()
    for asset in (wheel, sdist):
        shutil.copyfile(asset, output / asset.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release_record", "release_checkout", "download_dir", "output_dir"):
        parser.add_argument(name, type=Path)
    parser.add_argument("tag")
    parser.add_argument("revision")
    args = parser.parse_args()
    try:
        prepare(
            json.loads(args.release_record.read_text()), args.release_checkout, args.download_dir,
            args.output_dir, args.tag, args.revision,
        )
    except (BadZipFile, KeyError, OSError, ValueError, tarfile.TarError) as error:
        parser.exit(1, f"Cannot stage {args.tag}: {error}\n")


if __name__ == "__main__":
    main()
