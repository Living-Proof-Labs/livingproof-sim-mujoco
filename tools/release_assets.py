# SPDX-License-Identifier: Apache-2.0
"""Select required release products and only a byte-verified Debian candidate."""

import hashlib
import os
from pathlib import Path


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def regular(path: Path) -> bool:
    return path.is_file() and not path.is_symlink()


def product(dist: Path, pattern: str) -> Path:
    results = list(dist.glob(pattern))
    if len(results) != 1 or not regular(results[0]):
        raise SystemExit(f"Expected one required release product: {dist / pattern}")
    return results[0]


def select_assets(dist: Path, receipt: Path, debian_outcome: str) -> list[Path]:
    wheel = product(dist, "livingproof_sim_mujoco-*.whl")
    sdist = product(dist, "livingproof_sim_mujoco-*.tar.gz")
    assets = [
        wheel,
        sdist,
        product(dist, "wheelhouse.tar.gz"),
        product(dist, "runtime-amd64.tar.gz"),
    ]

    version = wheel.name.split("-")[1].replace(".dev", "~dev")
    stage = dist / "debian-candidate"
    candidate = stage / f"livingproof-sim-mujoco_{version}_amd64.deb"
    if debian_outcome == "success" and regular(candidate) and regular(receipt):
        if receipt.read_text() == f"{sha256(candidate)}  {candidate}\n":
            assets.append(candidate)
            return assets
    print("::warning title=Optional Debian package::No verified Debian package will be published.")
    return assets


def main():
    dist = Path("dist")
    assets = select_assets(
        dist, Path("artifacts/debian/candidate.sha256"), os.environ["DEBIAN_OUTCOME"]
    )
    sums = dist / "SHA256SUMS"
    sums.write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in sorted(assets, key=lambda p: p.name))
    )
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        output.write("assets<<MUJOCO_TESTED_ASSETS\n")
        for path in [*assets, sums]:
            output.write(f"{path}\n")
        output.write("MUJOCO_TESTED_ASSETS\n")


if __name__ == "__main__":
    main()
