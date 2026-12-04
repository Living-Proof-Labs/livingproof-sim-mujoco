# SPDX-License-Identifier: Apache-2.0
"""A stale deploy skip plus a pin-only push still lands the latest release on Pages (#306)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/verify.yml"


def _load():
    spec = importlib.util.spec_from_file_location("docs_catchup", ROOT / "tools/docs_catchup.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CATCHUP = _load()
Release = CATCHUP.Release


LIVE_HTML = """<!doctype html><html><body>
<a href="https://github.com/Living-Proof-Labs/livingproof-sim-mujoco/tree/86100920468af8edf7c38b7e739776c2944aafac">Docs: 3.10.8 · 86100920468a</a>
</body></html>
"""


@pytest.fixture
def latest():
    return Release(tag="v3.10.10", version="3.10.10", sha="28d54efdeadbeef" * 2 + "abcd")


def test_parses_the_live_docs_footer_version():
    assert CATCHUP.parse_live_version(LIVE_HTML) == "3.10.8"
    assert CATCHUP.parse_live_version("<html>no footer</html>") is None


def test_stale_skip_then_pin_only_push_deploys_the_latest_release_docs(latest):
    """Reproduce the v3.10.10 sequence: stale-main skip, then a pin-only push.

    Live Pages stayed on 3.10.8. The pin-only path must deploy 3.10.10, not skip.
    """
    live = "3.10.8"
    # The release run itself still uses the release-first path.
    release_run = CATCHUP.plan(
        release_created=True,
        assemble_ok=True,
        pin_only=False,
        live_version=live,
        latest=latest,
    )
    assert release_run.deploy is True and release_run.mode == "release"
    # After that deploy was skipped as stale, a pin-only main push follows.
    followup = CATCHUP.plan(
        release_created=False,
        assemble_ok=False,
        pin_only=True,
        live_version=live,
        latest=latest,
    )
    assert followup.deploy is True
    assert followup.mode == "catchup"
    assert followup.tag == "v3.10.10"
    assert followup.version == "3.10.10"
    assert followup.sha == latest.sha


def test_pin_only_does_not_deploy_when_live_docs_are_already_current(latest):
    result = CATCHUP.plan(
        release_created=False,
        assemble_ok=False,
        pin_only=True,
        live_version="3.10.10",
        latest=latest,
    )
    assert result.deploy is False
    assert result.mode == "skip"


def test_a_non_pin_only_push_without_a_new_release_does_not_deploy(latest):
    result = CATCHUP.plan(
        release_created=False,
        assemble_ok=False,
        pin_only=False,
        live_version="3.10.8",
        latest=latest,
    )
    assert result.deploy is False


def test_missing_live_version_still_catches_up_to_the_latest_release(latest):
    result = CATCHUP.plan(
        release_created=False,
        assemble_ok=False,
        pin_only=True,
        live_version=None,
        latest=latest,
    )
    assert result.deploy is True and result.mode == "catchup"


def test_latest_release_on_main_is_the_newest_stable_tag(tmp_path):
    import subprocess

    def git(*args, cwd=tmp_path):
        return subprocess.check_output(["git", *args], cwd=cwd, text=True)

    git("init")
    git("config", "user.email", "dev@example.com")
    git("config", "user.name", "dev")
    (tmp_path / "README").write_text("a\n")
    git("add", "README")
    git("commit", "-m", "one")
    git("tag", "v3.10.8")
    (tmp_path / "README").write_text("b\n")
    git("commit", "-am", "two")
    git("tag", "v3.10.10")
    git("tag", "v3.10.9-rc.1")  # prerelease, ignored
    (tmp_path / "README").write_text("c\n")
    git("commit", "-am", "pin only")
    found = CATCHUP.latest_release_on_main(tmp_path, lambda *a, cwd: git(*a))
    assert found.tag == "v3.10.10"
    assert found.version == "3.10.10"
    assert found.sha == git("rev-parse", "v3.10.10^{commit}").strip()


def test_live_fetch_is_retried_and_time_bounded(monkeypatch):
    calls = []

    class FakeResponse:
        def read(self):
            return LIVE_HTML.encode()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def opener(request, timeout):
        calls.append((request.full_url, timeout))
        if len(calls) < 2:
            raise TimeoutError("slow")
        return FakeResponse()

    html = CATCHUP.fetch_live_html(opener=opener)
    assert CATCHUP.parse_live_version(html) == "3.10.8"
    assert len(calls) == 2
    assert calls[0][0] == CATCHUP.PAGES_URL
    assert all(timeout == CATCHUP.FETCH_TIMEOUT_SECONDS for _, timeout in calls)
    assert 0 < CATCHUP.FETCH_TIMEOUT_SECONDS <= 60
    assert CATCHUP.FETCH_RETRIES >= 2


def test_ci_plans_docs_on_pin_only_and_does_not_change_when_releases_are_cut():
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    assert "docs-plan" in jobs
    plan = jobs["docs-plan"]
    assert "release-boundary" in plan["needs"]
    assert "tools/docs_catchup.py" in "\n".join(s.get("run", "") for s in plan["steps"])
    deploy = jobs["deploy-docs"]
    assert "docs-plan" in deploy["needs"]
    assert "needs.docs-plan.outputs.deploy == 'true'" in deploy["if"]
    # Release cutting is unchanged: pin-only still suppresses semantic-release.
    assert "release-needed == 'true'" in jobs["release"]["if"]
    assert jobs["release-boundary"]["outputs"]["release-needed"].startswith(
        "${{ steps.classify.outputs.release-needed"
    )


def test_catchup_deploy_produces_cli_evidence_from_the_tag_before_docs():
    """Catch-up skips this run's release-evidence, so it must invent the CLI inventory.

    Without artifacts/tests.xml and tests-context.json, tools/manual.py renders
    features.html as UNTESTED and tests/docs/test_manual.py fails task test:docs.
    """
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    steps = jobs["deploy-docs"]["steps"]
    docs = next(i for i, step in enumerate(steps) if step.get("run") == "task docs")
    reuse = next(step for step in steps if step.get("name") == "Reuse exact-release CLI evidence")
    assert reuse.get("if") == "needs.docs-plan.outputs.mode == 'release'"
    catchup = [
        (index, step) for index, step in enumerate(steps) if "catchup" in str(step.get("if", ""))
    ]
    assert catchup, "catch-up deploy-docs must produce CLI evidence before task docs"
    index, step = catchup[0]
    assert index < docs
    run = step.get("run") or ""
    assert "tests/test_cli.py" in run
    assert "--junitxml=artifacts/tests.xml" in run
    conftest = (ROOT / "tests/conftest.py").read_text()
    assert 'Path(report).name == "tests.xml"' in conftest
    assert "artifacts/tests-context.json" in conftest
