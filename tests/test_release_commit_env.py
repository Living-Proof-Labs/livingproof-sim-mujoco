# SPDX-License-Identifier: Apache-2.0
"""A catch-up deploy verifies the planned release commit, not the run's GITHUB_SHA (#319).

GitHub ignores step env overrides of default GITHUB_* variables, so a catch-up run on a
later main push always sees its own commit in GITHUB_SHA. The release guard must read
the planned commit from RELEASE_COMMIT.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/released_manual.py"
WORKFLOW = ROOT / ".github/workflows/verify.yml"


def _git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def _commit(root, message):
    _git(
        root,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "--allow-empty",
        "-qm",
        message,
    )
    return _git(root, "rev-parse", "HEAD")


@pytest.fixture
def catchup_checkout(tmp_path):
    """A published v1.2.3 checked out by tag while main has moved on."""
    _git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text("artifacts/\n")
    _git(tmp_path, "add", ".gitignore")
    released = _commit(tmp_path, "release 1.2.3")
    _git(tmp_path, "tag", "v1.2.3")
    later_main = _commit(tmp_path, "pin-only push after the release")
    _git(tmp_path, "checkout", "-q", "v1.2.3")
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts/release.json").write_text(
        json.dumps(
            dict(
                tag_name="v1.2.3",
                draft=False,
                prerelease=False,
                immutable=True,
                published_at="2026-12-05T00:00:00Z",
            )
        )
    )
    return tmp_path, released, later_main


def _run_guard(root, **env):
    base = {k: v for k, v in os.environ.items() if not k.startswith(("GITHUB_", "RELEASE_"))}
    base.update(VERSION="1.2.3", RELEASE_TAG="v1.2.3", **env)
    return subprocess.run(
        [sys.executable, str(SCRIPT)], cwd=root, env=base, capture_output=True, text=True
    )


def test_catchup_guard_passes_when_github_sha_is_the_later_main_commit(catchup_checkout):
    root, released, later_main = catchup_checkout
    assert released != later_main
    result = _run_guard(root, GITHUB_SHA=later_main, RELEASE_COMMIT=released)
    assert result.returncode == 0, result.stderr


def test_guard_still_rejects_a_planned_commit_that_is_not_the_checkout(catchup_checkout):
    root, released, later_main = catchup_checkout
    result = _run_guard(root, GITHUB_SHA=released, RELEASE_COMMIT=later_main)
    assert result.returncode != 0
    assert "must equal the verified commit" in result.stderr


def test_deploy_docs_passes_the_planned_commit_and_sets_no_reserved_github_vars():
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    assert jobs["deploy-docs"]["env"]["RELEASE_COMMIT"] == "${{ needs.docs-plan.outputs.sha }}"
    for name, job in jobs.items():
        scopes = [job.get("env", {})] + [step.get("env", {}) for step in job.get("steps", [])]
        for env in scopes:
            # GITHUB_TOKEN is a credential input, not a default variable GitHub pins.
            reserved = [k for k in env if k.startswith("GITHUB_") and k != "GITHUB_TOKEN"]
            assert not reserved, f"{name} overrides {reserved}, which GitHub ignores"


@pytest.mark.parametrize("planned", [None, ""], ids=["missing", "empty"])
def test_guard_fails_loudly_without_a_planned_commit(catchup_checkout, planned):
    """docs-plan publishing no sha must stop the deploy, never fall back to GITHUB_SHA."""
    root, released, _ = catchup_checkout
    env = {"GITHUB_SHA": released}
    if planned is not None:
        env["RELEASE_COMMIT"] = planned
    result = _run_guard(root, **env)
    assert result.returncode != 0
    assert ("RELEASE_COMMIT" in result.stderr) or ("full verified commit" in result.stderr)


def test_release_path_guard_passes_when_the_run_is_the_release_commit(catchup_checkout):
    """Release mode: the run's own commit is the release commit, and the guard passes."""
    root, released, _ = catchup_checkout
    result = _run_guard(root, GITHUB_SHA=released, RELEASE_COMMIT=released)
    assert result.returncode == 0, result.stderr


def test_deploy_docs_runs_guard_from_run_commit_not_tag_checkout(tmp_path):
    """Pre-#319 tags still read GITHUB_SHA; catch-up must run the run commit's guard (#332)."""
    import re

    deploy = yaml.safe_load(WORKFLOW.read_text())["jobs"]["deploy-docs"]
    steps = deploy["steps"]
    tag_checkout = next(
        i
        for i, step in enumerate(steps)
        if step.get("uses", "").startswith("actions/checkout@")
        and step.get("with", {}).get("ref") == "${{ needs.docs-plan.outputs.tag }}"
        and "path" not in step.get("with", {})
    )
    guard_checkout = next(
        i
        for i, step in enumerate(steps)
        if step.get("uses", "").startswith("actions/checkout@")
        and step.get("with", {}).get("ref") == "${{ github.sha }}"
        and step.get("with", {}).get("path")
    )
    guard_step = next(
        i
        for i, step in enumerate(steps)
        if step.get("name") == "Require the published immutable release for this exact commit"
    )
    build_step = next(i for i, step in enumerate(steps) if step.get("id") == "build-manual")
    assert tag_checkout < guard_step < build_step
    assert guard_checkout < guard_step

    guard_path = steps[guard_checkout]["with"]["path"]
    assert steps[guard_checkout]["with"]["persist-credentials"] is False
    guard_run = steps[guard_step]["run"]
    match = re.search(r"^\s*python3\s+(\S*released_manual\.py)\s*$", guard_run, re.MULTILINE)
    assert match, f"missing released_manual.py call in deploy-docs guard:\n{guard_run}"
    script_rel = match.group(1)
    assert script_rel == f"{guard_path}/tools/released_manual.py"
    assert f"rm -rf {guard_path}" in guard_run

    # Simulate v3.10.17: its tag checkout carries a pre-#319 guard that reads GITHUB_SHA.
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-q")
    (origin / ".gitignore").write_text("artifacts/\n")
    (origin / "tools").mkdir()
    (origin / "tools/released_manual.py").write_text(
        "import os, subprocess, sys\n"
        "head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()\n"
        "if head != os.environ['GITHUB_SHA']:\n"
        "    sys.exit(f'pre-#319 guard saw GITHUB_SHA={os.environ[\"GITHUB_SHA\"]} != HEAD={head}')\n"
    )
    _git(origin, "add", ".gitignore", "tools/released_manual.py")
    released = _commit(origin, "release 3.10.17")
    _git(origin, "tag", "v3.10.17")

    (origin / "tools/released_manual.py").write_text(SCRIPT.read_text())
    _git(origin, "add", "tools/released_manual.py")
    later_main = _commit(origin, "fix: catch-up guard reads RELEASE_COMMIT and runs from run sha")

    tag_work = tmp_path / "workspace"
    subprocess.check_call(["git", "clone", "-q", str(origin), str(tag_work)])
    _git(tag_work, "checkout", "-q", "v3.10.17")
    guard_work = tag_work / guard_path
    subprocess.check_call(["git", "clone", "-q", str(origin), str(guard_work)])
    _git(guard_work, "checkout", "-q", later_main)

    (tag_work / "artifacts").mkdir(exist_ok=True)
    (tag_work / "artifacts/release.json").write_text(
        json.dumps(
            {
                "tag_name": "v3.10.17",
                "draft": False,
                "prerelease": False,
                "immutable": True,
                "published_at": "2026-12-05T00:00:00Z",
            }
        )
    )
    assert _git(tag_work, "status", "--porcelain") == ""

    base = {k: v for k, v in os.environ.items() if not k.startswith(("GITHUB_", "RELEASE_"))}
    base.update(
        VERSION="3.10.17",
        RELEASE_TAG="v3.10.17",
        RELEASE_COMMIT=released,
        GITHUB_SHA=later_main,
    )
    # Confirm the tag's own pre-#319 copy fails under catch-up conditions.
    tag_result = subprocess.run(
        [sys.executable, str(tag_work / "tools/released_manual.py")],
        cwd=tag_work,
        env=base,
        capture_output=True,
        text=True,
        check=False,
    )
    assert tag_result.returncode != 0
    assert "pre-#319 guard saw GITHUB_SHA=" in tag_result.stderr

    # The command configured in deploy-docs must pass by executing the run commit's copy.
    workflow_result = subprocess.run(
        [sys.executable, str(tag_work / script_rel)],
        cwd=tag_work,
        env=base,
        capture_output=True,
        text=True,
        check=False,
    )
    assert workflow_result.returncode == 0, workflow_result.stderr
