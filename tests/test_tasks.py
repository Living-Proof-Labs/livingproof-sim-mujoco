# SPDX-License-Identifier: Apache-2.0
"""Preserve the host contract while routing prepared-container commands directly."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.parametrize("task,build", [("setup", False), ("test", False), ("package", False)])
def test_host_dispatch_keeps_compose(tmp_path, task, build):
    """Given a host, contributor tasks still invoke the Compose tooling service."""
    log = tmp_path / "calls"
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$TASK_TEST_LOG"\n')
    docker.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "TASK_TEST_LOG": str(log)}
    env.pop("LIVINGPROOF_TOOLING", None)
    subprocess.run(["bash", "tools/run-task.sh", task], env=env, check=True)
    assert log.read_text().splitlines() == [
        "compose",
        "run",
        "--rm",
        *(["--build"] if build else []),
        "tooling",
        "task",
        "-t",
        "Taskfile.runtime.yml",
        task,
    ]


def test_bare_task_lists_commands_without_docker(tmp_path):
    """Given only Task on PATH, bare task succeeds and advertises the preview."""
    shutil.copy2(shutil.which("task"), tmp_path / "task")
    env = {**os.environ, "PATH": str(tmp_path)}
    result = subprocess.run([str(tmp_path / "task")], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "preview" in result.stdout
    assert "setup" in result.stdout


@pytest.mark.parametrize(
    "version,supported",
    [("3.54.0", True), ("3.55.0", True), ("3.55.01", False)],
)
def test_task_reference_checks_reviewed_versions(tmp_path, version, supported):
    """The tooling and browser Task versions are exact, not substring matches."""
    real_task = shutil.which("task")
    assert real_task is not None
    task = tmp_path / "task"
    task.write_text(
        "#!/bin/sh\n"
        'if [ "$2" = "--version" ]; then printf "%s\\n" "$TASK_TEST_VERSION"; '
        'else exec "$REAL_TASK" "$@"; fi\n'
    )
    task.chmod(0o755)
    result = subprocess.run(
        [sys.executable, "tools/task_reference.py", "--check"],
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "REAL_TASK": real_task,
            "TASK_TEST_VERSION": version,
        },
        capture_output=True,
        text=True,
    )
    if supported:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0
        assert f"found {version}" in result.stderr


def test_devcontainer_exposes_view_port_without_public_visibility():
    """Given the container definition, the view port is forwarded without public access configuration."""
    config = json.loads(Path(".devcontainer/devcontainer.json").read_text())
    assert config["forwardPorts"] == [8000]
    assert config["postCreateCommand"] == "task setup"
    assert "visibility" not in config["portsAttributes"]["8000"]


def _runtime_test_commands():
    import yaml

    tasks = yaml.safe_load(Path("Taskfile.runtime.yml").read_text())["tasks"]
    return [command for command in tasks["test"]["cmds"] if isinstance(command, str)]


def test_the_development_image_uses_shared_pinned_image():
    """Tooling and browser services use the shared pinned images with no repo-local Dockerfile."""
    import yaml

    assert not Path("Dockerfile").exists()
    compose = yaml.safe_load(Path("compose.yaml").read_text())["services"]
    assert compose["tooling"]["image"].startswith("ghcr.io/living-proof-labs/livingproof:")
    assert "-development@sha256:" in compose["tooling"]["image"]
    assert compose["browser"]["image"].startswith("ghcr.io/living-proof-labs/browser-development:")
    assert "@sha256:" in compose["browser"]["image"]


# These modules have their own Taskfile tasks, not the main CI ``test`` task.
# Same collection guard as livingproof-sim-mujoco#88 (423d428), landed here
# because that PR is still open. A glob rewrite of task test would fight #88's
# explicit list and the tests that require filenames in the task commands.
_SEPARATE_TEST_MODULES = frozenset(
    {
        "tests/test_preview.py",
    }
)


def test_runtime_test_task_collects_every_unit_test_module():
    """A new tests/test_*.py must be listed in the CI test task.

    CI calls pytest on an explicit file list. A module that is not on that
    list can fail locally and still leave MuJoCo tests green (livingproof-sim-mujoco#88).
    tests/docs/ is collected by ``task test:docs``; test_preview.py by ``task test:preview``.
    """
    commands = "\n".join(_runtime_test_commands())
    missing = []
    for path in sorted(Path("tests").glob("test_*.py")):
        relative = path.as_posix()
        if relative in _SEPARATE_TEST_MODULES:
            continue
        if relative not in commands:
            missing.append(relative)
    assert missing == []
