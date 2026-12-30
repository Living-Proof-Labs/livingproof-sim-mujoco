# SPDX-License-Identifier: Apache-2.0
"""Tests for the MuJoCo origin scenario workflow and report verification helper."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import verify_scenario_report as verifier  # noqa: E402

COMMIT_SHA = "a" * 40
WHEEL_NAME = "livingproof_sim_mujoco-9.5.12.dev3-py3-none-any.whl"
WHEEL_VERSION = "9.5.12.dev3"


def _make_mcap(messages: list[tuple[int, int, bytes]]) -> bytes:
    """Build a minimal valid uncompressed MCAP file with Header, Message, and Footer."""
    parts = [verifier.MCAP_MAGIC]
    header = struct.pack("<II", 0, 0)
    parts.append(struct.pack("<BQ", verifier.OP_HEADER, len(header)) + header)
    for channel_id, log_time, payload in messages:
        body = struct.pack("<HIQQ", channel_id, 0, log_time, log_time) + payload
        parts.append(struct.pack("<BQ", verifier.OP_MESSAGE, len(body)) + body)
    footer = struct.pack("<QQI", 0, 0, 0)
    parts.append(struct.pack("<BQ", verifier.OP_FOOTER, len(footer)) + footer)
    parts.append(verifier.MCAP_MAGIC)
    return b"".join(parts)


def _build_valid_report(
    tmp_path: Path,
    *,
    run_id: str = "01a2c70e-f39b-7add-a554-36a49b3bfe64",
    evaluator_ids: tuple[str, ...] = ("livingproof-run-integrity", "livingproof-scenario"),
    view_ids: tuple[str, ...] = ("livingproof-run-integrity", "livingproof-scenario"),
    sim_name: str = "mujoco",
    sim_version: str = WHEEL_VERSION,
    robot_name: str = "go1",
    commit: str = COMMIT_SHA,
    video_bytes: bytes = verifier.WEBM_EBML_MAGIC + b"\x00" * 64,
    mcap_bytes: bytes | None = None,
) -> tuple[Path, dict[str, str]]:
    report_dir = tmp_path / "report"
    run_dir = report_dir / "runs" / run_id
    obs_dir = run_dir / "observation"
    vid_dir = run_dir / "video"
    views_dir = report_dir / "evaluators"
    for folder in (obs_dir, vid_dir, views_dir):
        folder.mkdir(parents=True, exist_ok=True)

    (report_dir / ".nojekyll").write_text("", encoding="utf-8")
    (report_dir / "index.html").write_text(
        "<div id='runs-list'></div><div id='run-detail'></div>", encoding="utf-8"
    )
    (report_dir / "index.json").write_text(
        json.dumps({"runs": [{"id": run_id, "manifest": f"runs/{run_id}/run.json"}]}),
        encoding="utf-8",
    )
    (views_dir / "views.json").write_text(
        json.dumps({"format": "livingproof-evaluator-views/0", "views": {k: {} for k in view_ids}}),
        encoding="utf-8",
    )

    if mcap_bytes is None:
        pose_a = json.dumps({"values": {"base_pose": {"position": [0.0, 0.0, 0.35]}}}).encode()
        pose_b = json.dumps({"values": {"base_pose": {"position": [0.5, 0.0, 0.36]}}}).encode()
        mcap_bytes = _make_mcap([(1, 1_000, pose_a), (1, 2_000, pose_b)])
    (obs_dir / "sim-observations.mcap").write_bytes(mcap_bytes)
    (vid_dir / "trial.webm").write_bytes(video_bytes)

    run_doc = {
        "id": run_id,
        "verdict": "PASS",
        "scenario": {"id": "walk-hallway", "version": "0.2.0"},
        "provenance": {
            "simulator": {"name": sim_name, "version": sim_version},
            "robot": {"name": robot_name},
            "commit": commit,
        },
        "evaluators": [{"id": eid, "verdict": "PASS"} for eid in evaluator_ids],
        "artifacts": [
            {"path": "observation/sim-observations.mcap", "role": "observation"},
            {
                "path": "video/trial.webm",
                "role": "video",
                "size_bytes": len(video_bytes),
            },
        ],
    }
    (run_dir / "run.json").write_text(json.dumps(run_doc), encoding="utf-8")

    env = {
        "EXPECTED_ROBOT": "go1",
        "EXPECTED_COMMIT": COMMIT_SHA,
        "WHEEL_NAME": WHEEL_NAME,
        "WHEEL_SHA256": "b" * 64,
        "IMAGE_REF": "ghcr.io/living-proof-labs/livingproof:17.9.29@sha256:" + "0" * 64,
        "VERIFIER_VERSION": "20.19.10",
        "RESULTS_ARTIFACT_ID": "12345",
        "REPORT_ARTIFACT": "mujoco-origin-report-1-1",
        "REPORT_DIR": str(report_dir),
        "EXPECTED_RUNS": json.dumps(
            [{"label": "walk-hallway", "outcome": "success", "run_id": run_id}]
        ),
    }
    return report_dir, env


def test_verify_report_accepts_valid_origin_report(tmp_path: Path):
    _report_dir, env = _build_valid_report(tmp_path)
    errors, summary = verifier.verify_report(env)
    assert errors == []
    assert "walk-hallway@0.2.0" in summary
    assert WHEEL_VERSION in summary
    assert "video/trial.webm" in summary


def test_verify_report_rejects_extra_or_missing_evaluators(tmp_path: Path):
    _report_dir, env = _build_valid_report(
        tmp_path / "extra",
        evaluator_ids=("ai-agent", "livingproof-run-integrity", "livingproof-scenario"),
    )
    errors, _summary = verifier.verify_report(env)
    assert any("ai-agent" in err for err in errors)

    _report_dir2, env2 = _build_valid_report(
        tmp_path / "missing_view",
        view_ids=("livingproof-run-integrity",),
    )
    errors2, _summary2 = verifier.verify_report(env2)
    assert any("evaluator views" in err for err in errors2)


def test_verify_report_rejects_wrong_provenance_and_bad_media(tmp_path: Path):
    _r1, env1 = _build_valid_report(tmp_path / "sim", sim_name="gazebo")
    errors1, _ = verifier.verify_report(env1)
    assert any("simulator.name" in err for err in errors1)

    _r2, env2 = _build_valid_report(tmp_path / "ver", sim_version="9.5.11")
    errors2, _ = verifier.verify_report(env2)
    assert any("simulator.version" in err for err in errors2)

    _r3, env3 = _build_valid_report(tmp_path / "webm", video_bytes=b"not-a-webm-file")
    errors3, _ = verifier.verify_report(env3)
    assert any("EBML header" in err for err in errors3)

    bad_mcap = _make_mcap([(1, 5_000, b"{}"), (1, 1_000, b"{}")])
    _r4, env4 = _build_valid_report(tmp_path / "mcap", mcap_bytes=bad_mcap)
    errors4, _ = verifier.verify_report(env4)
    assert any("log_time decreased" in err for err in errors4)

    _r5, env5 = _build_valid_report(tmp_path / "commit", commit="c" * 40)
    errors5, _ = verifier.verify_report(env5)
    assert any("provenance.commit" in err for err in errors5)


def test_verify_report_rejects_path_traversal(tmp_path: Path):
    report_dir, env = _build_valid_report(tmp_path)
    run_id = json.loads(env["EXPECTED_RUNS"])[0]["run_id"]
    run_json = report_dir / "runs" / run_id / "run.json"
    doc = json.loads(run_json.read_text(encoding="utf-8"))
    doc["artifacts"][1]["path"] = "../../outside.webm"
    run_json.write_text(json.dumps(doc), encoding="utf-8")
    errors, _ = verifier.verify_report(env)
    assert any("unsafe relative artifact path" in err for err in errors)


def test_wheel_version_parses_pep440_filename():
    assert verifier.wheel_version(WHEEL_NAME) == WHEEL_VERSION
    assert verifier.wheel_version("livingproof_sim_mujoco-10.0.0-py3-none-any.whl") == "10.0.0"
    assert verifier.wheel_version("other_pkg-1.0.0-py3-none-any.whl") is None


def test_scenarios_workflow_and_pages_overlay_wiring():
    scenarios_wf = yaml.safe_load((ROOT / ".github/workflows/scenarios.yml").read_text())
    assert scenarios_wf["name"] == "MuJoCo scenario verification"
    triggers = scenarios_wf[True] if True in scenarios_wf else scenarios_wf["on"]
    assert "workflow_dispatch" in triggers
    assert "pull_request" in triggers
    image_ref = scenarios_wf["env"]["DEFAULT_IMAGE_REF"]
    assert image_ref.startswith("ghcr.io/living-proof-labs/livingproof:")
    assert "@sha256:" in image_ref

    steps = scenarios_wf["jobs"]["scenarios"]["steps"]
    verify_steps = [
        s for s in steps if str(s.get("uses", "")).startswith("Living-Proof-Labs/verify-action@")
    ]
    assert len(verify_steps) == 2
    for step in verify_steps:
        assert "@sha256:" not in step["uses"]
        assert step["with"]["sim"] == "mujoco"
        assert step["with"]["media"] == "true"
        assert step["with"]["evaluators"] == (
            "scenarios/run-integrity-evaluator.json scenarios/scenario-evaluator.json"
        )
    assert any(str(s.get("uses", "")).startswith("Living-Proof-Labs/report-action@") for s in steps)

    descriptors = sorted((ROOT / "scenarios").glob("*.json"))
    ids = {json.loads(p.read_text(encoding="utf-8"))["id"] for p in descriptors}
    assert ids == verifier.REQUIRED_EVALUATORS

    for wf_name in ("manual-previews.yml", "verify.yml"):
        doc = yaml.safe_load((ROOT / ".github/workflows" / wf_name).read_text())
        deploy_steps = doc["jobs"]["deploy-docs"]["steps"]
        publish = next(s for s in deploy_steps if "publish-pr-previews@" in str(s.get("uses", "")))
        assert publish["with"]["overlay-workflow"] == "scenarios.yml"
        assert publish["with"]["overlay-artifact"] == "pr-preview-reports"
        assert publish["with"]["overlay-subdir"] == "reports"
        assert publish["with"]["overlay-default-branch"] == "true"

    previews_wf = yaml.safe_load((ROOT / ".github/workflows/manual-previews.yml").read_text())
    preview_triggers = previews_wf[True] if True in previews_wf else previews_wf["on"]
    assert "MuJoCo scenario verification" in preview_triggers["workflow_run"]["workflows"]
