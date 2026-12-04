# SPDX-License-Identifier: Apache-2.0
"""Catch up Pages to the latest release after a stale deploy skip and a pin-only push (#306).

Does not cut a release. A new consumer release still goes through the existing
release-first deploy-docs path.
"""

from __future__ import annotations

import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from released_manual import visible_text  # noqa: E402

PAGES_URL = "https://docs.livingprooflabs.com/livingproof-sim-mujoco/"
# The remaining Pages fetch is retried and time-bounded.
FETCH_TIMEOUT_SECONDS = 20
FETCH_RETRIES = 3
STABLE_TAG = re.compile(r"^v([0-9]+)\.([0-9]+)\.([0-9]+)$")
DOCS_VERSION = re.compile(r"Docs:\s*([0-9]+\.[0-9]+\.[0-9]+)")


@dataclass(frozen=True)
class Release:
    tag: str
    version: str
    sha: str


@dataclass(frozen=True)
class Plan:
    deploy: bool
    mode: str
    tag: str = ""
    version: str = ""
    sha: str = ""
    reason: str = ""


def version_tuple(version: str) -> tuple[int, int, int]:
    major, minor, patch = version.split(".")
    return int(major), int(minor), int(patch)


def parse_live_version(html: str) -> str | None:
    match = DOCS_VERSION.search(visible_text(html))
    return match.group(1) if match else None


def needs_catchup(live_version: str | None, latest_version: str) -> bool:
    if live_version is None:
        return True
    return version_tuple(live_version) < version_tuple(latest_version)


def latest_release_on_main(root: Path, git) -> Release | None:
    raw = git("tag", "--merged", "HEAD", "--list", "v*", cwd=root)
    tags = []
    for line in raw.splitlines():
        match = STABLE_TAG.fullmatch(line.strip())
        if match:
            tags.append(
                (tuple(int(part) for part in match.groups()), match.group(0), match.group(0)[1:])
            )
    if not tags:
        return None
    _, tag, version = max(tags)
    sha = git("rev-parse", f"{tag}^{{commit}}", cwd=root).strip()
    return Release(tag=tag, version=version, sha=sha)


def fetch_live_html(
    url: str = PAGES_URL,
    *,
    opener=urllib.request.urlopen,
    timeout: int = FETCH_TIMEOUT_SECONDS,
    retries: int = FETCH_RETRIES,
) -> str:
    last_error: Exception | None = None
    for _ in range(retries):
        try:
            with opener(urllib.request.Request(url, method="GET"), timeout=timeout) as response:
                return response.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            last_error = error
    raise RuntimeError(f"failed to read live docs at {url}") from last_error


def plan(
    *,
    release_created: bool,
    assemble_ok: bool,
    pin_only: bool,
    live_version: str | None,
    latest: Release | None,
) -> Plan:
    if release_created and assemble_ok:
        return Plan(
            deploy=True,
            mode="release",
            tag=latest.tag if latest else "",
            version=latest.version if latest else "",
            sha=latest.sha if latest else "",
            reason="New published release; deploy through the release-first path.",
        )
    if pin_only and latest is not None and needs_catchup(live_version, latest.version):
        return Plan(
            deploy=True,
            mode="catchup",
            tag=latest.tag,
            version=latest.version,
            sha=latest.sha,
            reason=(
                f"Pin-only push after a stale deploy skip; live docs "
                f"{live_version or 'unknown'} are older than {latest.version}."
            ),
        )
    return Plan(deploy=False, mode="skip", reason="No Pages catch-up required.")


def write_output(path: Path, result: Plan) -> None:
    lines = [
        f"deploy={'true' if result.deploy else 'false'}",
        f"mode={result.mode}",
        f"tag={result.tag}",
        f"version={result.version}",
        f"sha={result.sha}",
    ]
    path.open("a").write("\n".join(lines) + "\n")


def git(*args, cwd: Path) -> str:
    import subprocess

    return subprocess.check_output(["git", *args], cwd=cwd, text=True)


def env_flag(name: str) -> bool:
    return os.environ.get(name, "").lower() == "true"


if __name__ == "__main__":
    root = Path(os.environ.get("GITHUB_WORKSPACE") or ".")
    latest = latest_release_on_main(root, git)
    release_created = env_flag("RELEASE_CREATED")
    assemble_ok = os.environ.get("ASSEMBLE_RESULT", "") == "success"
    pin_only = os.environ.get("RELEASE_NEEDED", "true").lower() == "false"
    if release_created and assemble_ok:
        # Prefer the just-published release identity from the workflow.
        tag = os.environ["RELEASE_TAG"]
        version = os.environ["VERSION"]
        sha = os.environ["RELEASE_SHA"]
        latest = Release(tag=tag, version=version, sha=sha)
        live_version = None
    else:
        live_version = parse_live_version(fetch_live_html())
    result = plan(
        release_created=release_created,
        assemble_ok=assemble_ok,
        pin_only=pin_only,
        live_version=live_version,
        latest=latest,
    )
    print(result.reason)
    if output := os.environ.get("GITHUB_OUTPUT"):
        write_output(Path(output), result)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        Path(summary).open("a").write(f"## Docs deploy plan\n{result.reason}\n")
    if not result.deploy and release_created and assemble_ok:
        # The release path must always plan a deploy; a bug would hide Pages.
        sys.exit("release path did not plan a docs deploy")
