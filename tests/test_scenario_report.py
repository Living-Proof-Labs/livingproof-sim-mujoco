# SPDX-License-Identifier: Apache-2.0
"""Tests for the MuJoCo origin scenario workflow and report verification helper."""

from __future__ import annotations

import json
import re
import struct
import sys
import zlib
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
RUN_ID_1 = "01a2c70e-f39b-7add-a554-36a49b3bfe64"
RUN_ID_2 = "01a2c710-5c19-7147-9305-05515588c899"
FULL_SHA_USES_RE = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")


def _make_mcap(messages: list[tuple[int, int, bytes]], *, chunked: bool = False) -> bytes:
    """Build a minimal valid uncompressed MCAP file (optionally wrapped in an OP_CHUNK)."""
    parts = [verifier.MCAP_MAGIC]
    header = struct.pack("<II", 0, 0)
    parts.append(struct.pack("<BQ", verifier.OP_HEADER, len(header)) + header)
    msg_records = b"".join(
        struct.pack("<BQ", verifier.OP_MESSAGE, len(body)) + body
        for body in (
            struct.pack("<HIQQ", channel_id, 0, log_time, log_time) + payload
            for channel_id, log_time, payload in messages
        )
    )
    if chunked:
        crc = zlib.crc32(msg_records) & 0xFFFFFFFF
        comp = b""
        chunk_body = (
            struct.pack("<QQQI", 0, 0, len(msg_records), crc)
            + struct.pack("<I", len(comp))
            + comp
            + struct.pack("<Q", len(msg_records))
            + msg_records
        )
        parts.append(struct.pack("<BQ", verifier.OP_CHUNK, len(chunk_body)) + chunk_body)
    else:
        parts.append(msg_records)
    footer = struct.pack("<QQI", 0, 0, 0)
    parts.append(struct.pack("<BQ", verifier.OP_FOOTER, len(footer)) + footer)
    parts.append(verifier.MCAP_MAGIC)
    return b"".join(parts)


def _valid_mcap(*, chunked: bool = False) -> bytes:
    pose_a = json.dumps({"values": {"base_pose": {"position": [0.0, 0.0, 0.35]}}}).encode()
    pose_b = json.dumps({"values": {"base_pose": {"position": [0.5, 0.0, 0.36]}}}).encode()
    return _make_mcap([(1, 1_000, pose_a), (1, 2_000, pose_b)], chunked=chunked)


def _write_run(
    report_dir: Path,
    *,
    run_id: str,
    scenario_id: str = "walk-hallway",
    scenario_version: str = "0.2.0",
    evaluators: object = None,
    sim_name: str = "mujoco",
    sim_version: str = WHEEL_VERSION,
    robot_name: str = "go1",
    commit: str = COMMIT_SHA,
    video_bytes: bytes = verifier.WEBM_EBML_MAGIC + b"\x00" * 64,
    mcap_bytes: bytes | None = None,
    size_bytes: object = "AUTO",
) -> None:
    run_dir = report_dir / "runs" / run_id
    obs_dir = run_dir / "observation"
    vid_dir = run_dir / "video"
    obs_dir.mkdir(parents=True, exist_ok=True)
    vid_dir.mkdir(parents=True, exist_ok=True)
    (obs_dir / "sim-observations.mcap").write_bytes(
        _valid_mcap() if mcap_bytes is None else mcap_bytes
    )
    (vid_dir / "trial.webm").write_bytes(video_bytes)
    if evaluators is None:
        evaluators = [
            {"id": "livingproof-run-integrity", "verdict": "PASS"},
            {"id": "livingproof-scenario", "verdict": "PASS"},
        ]
    video_artifact: dict[str, object] = {"path": "video/trial.webm", "role": "video"}
    if size_bytes == "AUTO":
        video_artifact["size_bytes"] = len(video_bytes)
    else:
        video_artifact["size_bytes"] = size_bytes
    run_doc = {
        "id": run_id,
        "verdict": "PASS",
        "scenario": {"id": scenario_id, "version": scenario_version},
        "provenance": {
            "simulator": {"name": sim_name, "version": sim_version},
            "robot": {"name": robot_name},
            "commit": commit,
        },
        "evaluators": evaluators,
        "artifacts": [
            {
                "path": "observation/sim-observations.mcap",
                "role": "observation",
                "media_type": "application/x-mcap",
            },
            {
                "path": "observation/sidecar.json",
                "role": "observation",
                "media_type": "application/json",
            },
            video_artifact,
        ],
    }
    (run_dir / "run.json").write_text(json.dumps(run_doc), encoding="utf-8")


def _build_valid_report(
    tmp_path: Path,
    *,
    run_id: str = RUN_ID_1,
    evaluators: object = None,
    view_ids: tuple[str, ...] = ("livingproof-run-integrity", "livingproof-scenario"),
    sim_name: str = "mujoco",
    sim_version: str = WHEEL_VERSION,
    robot_name: str = "go1",
    commit: str = COMMIT_SHA,
    video_bytes: bytes = verifier.WEBM_EBML_MAGIC + b"\x00" * 64,
    mcap_bytes: bytes | None = None,
    size_bytes: object = "AUTO",
) -> tuple[Path, dict[str, str]]:
    report_dir = tmp_path / "report"
    views_dir = report_dir / "evaluators"
    views_dir.mkdir(parents=True, exist_ok=True)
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
    _write_run(
        report_dir,
        run_id=run_id,
        evaluators=evaluators,
        sim_name=sim_name,
        sim_version=sim_version,
        robot_name=robot_name,
        commit=commit,
        video_bytes=video_bytes,
        mcap_bytes=mcap_bytes,
        size_bytes=size_bytes,
    )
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


def test_verify_report_accepts_valid_multi_run_and_chunked_mcap(tmp_path: Path):
    report_dir, env = _build_valid_report(tmp_path, mcap_bytes=_valid_mcap(chunked=True))
    _write_run(
        report_dir,
        run_id=RUN_ID_2,
        scenario_id="walk-hallway-doorway-90cm",
        scenario_version="0.1.0",
    )
    (report_dir / "index.json").write_text(
        json.dumps(
            {
                "runs": [
                    {"id": RUN_ID_1, "manifest": f"runs/{RUN_ID_1}/run.json"},
                    {"id": RUN_ID_2, "manifest": f"runs/{RUN_ID_2}/run.json"},
                ]
            }
        ),
        encoding="utf-8",
    )
    env["EXPECTED_RUNS"] = json.dumps(
        [
            {"label": "walk-hallway", "outcome": "success", "run_id": RUN_ID_1},
            {"label": "walk-hallway-doorway-90cm", "outcome": "success", "run_id": RUN_ID_2},
        ]
    )
    errors, summary = verifier.verify_report(env)
    assert errors == []
    assert "walk-hallway@0.2.0" in summary
    assert "walk-hallway-doorway-90cm@0.1.0" in summary
    assert WHEEL_VERSION in summary
    assert "video/trial.webm" in summary


def test_verify_report_rejects_extra_duplicate_or_missing_evaluators(tmp_path: Path):
    _r1, env1 = _build_valid_report(
        tmp_path / "extra",
        evaluators=[
            {"id": "ai-agent"},
            {"id": "livingproof-run-integrity"},
            {"id": "livingproof-scenario"},
        ],
    )
    errors1, _ = verifier.verify_report(env1)
    assert any("ai-agent" in err for err in errors1)

    _r2, env2 = _build_valid_report(
        tmp_path / "dup",
        evaluators=[
            {"id": "livingproof-run-integrity"},
            {"id": "livingproof-run-integrity"},
            {"id": "livingproof-scenario"},
        ],
    )
    errors2, _ = verifier.verify_report(env2)
    assert any("duplicate evaluator" in err for err in errors2)

    _r3, env3 = _build_valid_report(
        tmp_path / "nondict",
        evaluators=["livingproof-run-integrity", {"id": "livingproof-scenario"}],
    )
    errors3, _ = verifier.verify_report(env3)
    assert any("must be an object" in err for err in errors3)

    _r4, env4 = _build_valid_report(
        tmp_path / "missing_view",
        view_ids=("livingproof-run-integrity",),
    )
    errors4, _ = verifier.verify_report(env4)
    assert any("evaluator views" in err for err in errors4)


def test_verify_report_rejects_wrong_provenance_and_bad_media(tmp_path: Path):
    _r1, env1 = _build_valid_report(tmp_path / "sim", sim_name="gazebo")
    assert any("simulator.name" in err for err in verifier.verify_report(env1)[0])

    _r2, env2 = _build_valid_report(tmp_path / "ver", sim_version="9.5.11")
    assert any("simulator.version" in err for err in verifier.verify_report(env2)[0])

    _r3, env3 = _build_valid_report(tmp_path / "webm", video_bytes=b"not-a-webm-file")
    assert any("EBML header" in err for err in verifier.verify_report(env3)[0])

    _r3b, env3b = _build_valid_report(tmp_path / "bool_size", size_bytes=True)
    assert any("invalid size_bytes" in err for err in verifier.verify_report(env3b)[0])

    _r3c, env3c = _build_valid_report(tmp_path / "bad_size", size_bytes=999)
    assert any("size mismatch" in err for err in verifier.verify_report(env3c)[0])

    bad_mcap = _make_mcap([(1, 5_000, b"{}"), (1, 1_000, b"{}")])
    _r4, env4 = _build_valid_report(tmp_path / "mcap", mcap_bytes=bad_mcap)
    assert any("log_time decreased" in err for err in verifier.verify_report(env4)[0])

    nan_pose = b'{"values":{"base_pose":{"position":[NaN,0,0.3]}}}'
    no_finite_mcap = _make_mcap([(1, 1_000, nan_pose), (1, 2_000, b"{}")])
    _r4b, env4b = _build_valid_report(tmp_path / "nan_pose", mcap_bytes=no_finite_mcap)
    assert any("no finite simulator base_pose" in err for err in verifier.verify_report(env4b)[0])

    _r5, env5 = _build_valid_report(tmp_path / "commit", commit="c" * 40)
    assert any("provenance.commit" in err for err in verifier.verify_report(env5)[0])

    _r6, env6 = _build_valid_report(tmp_path / "missing_wheel")
    env6["WHEEL_NAME"] = ""
    assert any("WHEEL_NAME" in err for err in verifier.verify_report(env6)[0])

    _r7, env7 = _build_valid_report(tmp_path / "missing_commit")
    env7["EXPECTED_COMMIT"] = ""
    assert any("EXPECTED_COMMIT" in err for err in verifier.verify_report(env7)[0])


def test_verify_report_rejects_traversal_symlinks_extra_runs_and_bad_shapes(tmp_path: Path):
    report_dir, env = _build_valid_report(tmp_path / "trav")
    run_json = report_dir / "runs" / RUN_ID_1 / "run.json"
    doc = json.loads(run_json.read_text(encoding="utf-8"))
    doc["artifacts"][2]["path"] = "../../outside.webm"
    run_json.write_text(json.dumps(doc), encoding="utf-8")
    assert any("unsafe relative artifact path" in err for err in verifier.verify_report(env)[0])

    _r_bad_id, env_bad_id = _build_valid_report(tmp_path / "bad_id")
    env_bad_id["EXPECTED_RUNS"] = json.dumps(
        [{"label": "walk-hallway", "outcome": "success", "run_id": "../escape"}]
    )
    assert any("Invalid run_id" in err for err in verifier.verify_report(env_bad_id)[0])

    _r_dup, env_dup = _build_valid_report(tmp_path / "dup_id")
    env_dup["EXPECTED_RUNS"] = json.dumps(
        [
            {"label": "a", "outcome": "success", "run_id": RUN_ID_1},
            {"label": "b", "outcome": "success", "run_id": RUN_ID_1},
        ]
    )
    assert any(
        "Duplicate EXPECTED_RUNS run_id" in err for err in verifier.verify_report(env_dup)[0]
    )

    _r_fail, env_fail = _build_valid_report(tmp_path / "fail_outcome")
    env_fail["EXPECTED_RUNS"] = json.dumps(
        [{"label": "walk-hallway", "outcome": "failure", "run_id": ""}]
    )
    errs_fail = verifier.verify_report(env_fail)[0]
    assert any("outcome" in err for err in errs_fail)
    assert any("did not produce a run_id" in err for err in errs_fail)

    report_dir_extra, env_extra = _build_valid_report(tmp_path / "extra_run")
    _write_run(report_dir_extra, run_id=RUN_ID_2)
    (report_dir_extra / "index.json").write_text(
        json.dumps({"runs": [{"id": RUN_ID_1}, {"id": RUN_ID_2}]}), encoding="utf-8"
    )
    errs_extra = verifier.verify_report(env_extra)[0]
    assert any("unexpected run(s)" in err for err in errs_extra)
    assert any("unexpected entries" in err for err in errs_extra)

    report_dir_sym, env_sym = _build_valid_report(tmp_path / "symlink")
    vid = report_dir_sym / "runs" / RUN_ID_1 / "video" / "trial.webm"
    outside = tmp_path / "real.webm"
    outside.write_bytes(vid.read_bytes())
    vid.unlink()
    vid.symlink_to(outside)
    assert any("symlink" in err for err in verifier.verify_report(env_sym)[0])

    report_dir_shape, env_shape = _build_valid_report(tmp_path / "bad_shape")
    (report_dir_shape / "index.json").write_text("[]", encoding="utf-8")
    (report_dir_shape / "runs" / RUN_ID_1 / "run.json").write_text(
        json.dumps({"provenance": "not-an-object", "evaluators": "bad", "artifacts": {}}),
        encoding="utf-8",
    )
    errs_shape = verifier.verify_report(env_shape)[0]
    assert any("index.json could not be parsed" in err for err in errs_shape)
    assert any("'provenance' object" in err for err in errs_shape)


def test_wheel_version_parses_pep440_filename():
    assert verifier.wheel_version(WHEEL_NAME) == WHEEL_VERSION
    assert verifier.wheel_version("livingproof_sim_mujoco-10.0.0-py3-none-any.whl") == "10.0.0"
    assert verifier.wheel_version("other_pkg-1.0.0-py3-none-any.whl") is None
    assert verifier.wheel_version(f"{WHEEL_NAME},{WHEEL_NAME}") is None


def test_scenarios_workflow_and_pages_overlay_wiring():
    scenarios_text = (ROOT / ".github/workflows/scenarios.yml").read_text(encoding="utf-8")
    scenarios_wf = yaml.safe_load(scenarios_text)
    assert scenarios_wf["name"] == "MuJoCo scenario verification"
    triggers = scenarios_wf[True] if True in scenarios_wf else scenarios_wf["on"]
    assert "workflow_dispatch" in triggers
    assert "pull_request" in triggers
    image_ref = scenarios_wf["env"]["DEFAULT_IMAGE_REF"]
    assert image_ref.startswith("ghcr.io/living-proof-labs/livingproof:")
    assert "@sha256:" in image_ref
    assert "^ghcr\\.io/living-proof-labs/livingproof:" in scenarios_text

    steps = scenarios_wf["jobs"]["scenarios"]["steps"]
    for step in steps:
        if "uses" in step:
            assert FULL_SHA_USES_RE.fullmatch(step["uses"]), f"unpinned action: {step['uses']}"

    verify_steps = [
        s for s in steps if str(s.get("uses", "")).startswith("Living-Proof-Labs/verify-action@")
    ]
    assert len(verify_steps) == 2
    for step in verify_steps:
        assert step["with"]["sim"] == "mujoco"
        assert step["with"]["media"] == "true"
        assert step["with"]["evaluators"] == (
            "scenarios/run-integrity-evaluator.json scenarios/scenario-evaluator.json"
        )

    report_steps = [
        s for s in steps if str(s.get("uses", "")).startswith("Living-Proof-Labs/report-action@")
    ]
    assert len(report_steps) == 1
    assert "retention-days" not in report_steps[0]["with"]

    descriptors = sorted((ROOT / "scenarios").glob("*.json"))
    ids = {json.loads(p.read_text(encoding="utf-8"))["id"] for p in descriptors}
    assert ids == verifier.REQUIRED_EVALUATORS

    for wf_name in ("manual-previews.yml", "verify.yml"):
        doc = yaml.safe_load((ROOT / ".github/workflows" / wf_name).read_text(encoding="utf-8"))
        deploy_steps = doc["jobs"]["deploy-docs"]["steps"]
        publish = next(s for s in deploy_steps if "publish-pr-previews@" in str(s.get("uses", "")))
        assert publish["with"]["overlay-workflow"] == "scenarios.yml"
        assert publish["with"]["overlay-artifact"] == "pr-preview-reports"
        assert publish["with"]["overlay-subdir"] == "docs/reports"
        assert publish["with"]["overlay-default-branch"] == "true"

    previews_wf = yaml.safe_load((ROOT / ".github/workflows/manual-previews.yml").read_text())
    preview_triggers = previews_wf[True] if True in previews_wf else previews_wf["on"]
    assert "MuJoCo scenario verification" in preview_triggers["workflow_run"]["workflows"]
    preview_steps = previews_wf["jobs"]["deploy-docs"]["steps"]
    for step in preview_steps:
        if "uses" in step:
            assert FULL_SHA_USES_RE.fullmatch(step["uses"]), f"unpinned action: {step['uses']}"
    download = next(s for s in preview_steps if s.get("id") == "download-report")
    assert "github.event.workflow_run.head_sha == steps.release.outputs.commit" in download["if"]
    assert download["with"]["name"] == "pr-preview-reports"
    assert download["with"]["run-id"] == "${{ github.event.workflow_run.id }}"
    previous_site = "https://docs.livingprooflabs.com/livingproof-sim-mujoco/"
    publish_versioned = next(
        s for s in preview_steps if s.get("name") == "Publish versioned release reports"
    )
    preserve_preview = next(
        s for s in preview_steps if s.get("name") == "Preserve published versioned reports"
    )
    assert publish_versioned["if"] == "steps.download-report.outcome == 'success'"
    assert publish_versioned["with"]["viewer-dir"] == "${{ runner.temp }}/mujoco-release-viewer"
    assert publish_versioned["with"]["report-version"] == "${{ steps.release.outputs.version }}"
    assert preserve_preview["if"] == (
        "steps.release.outputs.has-release == 'true' && steps.download-report.outcome != 'success'"
    )
    assert preserve_preview["with"]["preserve-previous"] == "true"
    image_pattern = (
        r"\Aghcr\.io/living-proof-labs/livingproof:[0-9]+\.[0-9]+\.[0-9]+@sha256:[0-9a-f]{64}\Z"
    )
    for step in (publish_versioned, preserve_preview):
        assert step["uses"] == publish_versioned["uses"]
        assert step["with"]["previous-site"] == previous_site
        assert step["with"]["output"] == ("${{ github.workspace }}/artifacts/manual/html/reports")
        assert step["with"]["upload-artifact"] == "false"
        assert re.fullmatch(image_pattern, step["with"]["image"]) is not None
        assert "reporter-version" not in step["with"]
        assert "results-version" not in step["with"]
    assemble = next(s for s in preview_steps if s.get("id") == "assemble")
    assert preview_steps.index(download) < preview_steps.index(publish_versioned)
    assert preview_steps.index(publish_versioned) < preview_steps.index(assemble)
    assert preview_steps.index(preserve_preview) < preview_steps.index(assemble)

    verify_wf = yaml.safe_load((ROOT / ".github/workflows/verify.yml").read_text(encoding="utf-8"))
    verify_deploy_steps = verify_wf["jobs"]["deploy-docs"]["steps"]
    preserve_release = next(
        s for s in verify_deploy_steps if s.get("name") == "Preserve published versioned reports"
    )
    assert preserve_release["if"] == "steps.fresh.outputs.deploy == 'true'"
    assert preserve_release["uses"] == publish_versioned["uses"]
    assert preserve_release["with"]["preserve-previous"] == "true"
    assert preserve_release["with"]["previous-site"] == previous_site
    assert preserve_release["with"]["output"] == "${{ runner.temp }}/release-manual/reports"
    assert preserve_release["with"]["upload-artifact"] == "false"
    assert re.fullmatch(image_pattern, preserve_release["with"]["image"]) is not None
    assert "reporter-version" not in preserve_release["with"]
    assert "results-version" not in preserve_release["with"]
    verify_assemble = next(
        s for s in verify_deploy_steps if "publish-pr-previews@" in str(s.get("uses", ""))
    )
    assert verify_deploy_steps.index(preserve_release) < verify_deploy_steps.index(verify_assemble)


def test_renovate_tracks_versioned_report_images() -> None:
    """Renovate must extract report-action image pins and exclude -development tags."""
    renovate = json.loads((ROOT / "renovate.json").read_text(encoding="utf-8"))
    targets = {
        ".github/workflows/verify.yml": 1,
        ".github/workflows/manual-previews.yml": 2,
    }
    for rel_path, expected_count in targets.items():
        text = (ROOT / rel_path).read_text(encoding="utf-8")
        assert "reporter-version:" not in text
        assert "results-version:" not in text
        workflow = yaml.safe_load(text)
        expected_refs = [
            step["with"]["image"]
            for job in workflow["jobs"].values()
            for step in job.get("steps", [])
            if str(step.get("uses", "")).startswith("Living-Proof-Labs/report-action@")
        ]
        assert len(expected_refs) == expected_count
        matched = []
        for manager in renovate.get("customManagers", []):
            file_patterns = [
                re.compile(p.strip("/")) for p in manager.get("managerFilePatterns", [])
            ]
            if not any(p.fullmatch(rel_path) for p in file_patterns):
                continue
            for pattern in manager.get("matchStrings", []):
                py_pattern = pattern.replace("(?<", "(?P<")
                for m in re.finditer(py_pattern, text):
                    matched.append((manager, m.groupdict()))
        assert len(matched) == expected_count
        for (manager, groups), ref in zip(matched, expected_refs, strict=True):
            assert manager["depNameTemplate"] == "ghcr.io/living-proof-labs/livingproof"
            assert manager["datasourceTemplate"] == "docker"
            assert manager["versioningTemplate"] == "docker"
            expected_version, expected_digest = ref.split(":", 1)[1].split("@", 1)
            assert groups["currentValue"] == expected_version
            assert groups["currentDigest"] == expected_digest
            dev_text = text.replace(f"{expected_version}@", f"{expected_version}-development@")
            py_pattern = manager["matchStrings"][0].replace("(?<", "(?P<")
            assert not re.search(py_pattern, dev_text)

    allowed_rules = [
        rule
        for rule in renovate.get("packageRules", [])
        if rule.get("matchManagers") == ["custom.regex"]
        and rule.get("matchDatasources") == ["docker"]
        and rule.get("matchPackageNames") == ["ghcr.io/living-proof-labs/livingproof"]
    ]
    assert len(allowed_rules) == 1
    allowed = re.compile(allowed_rules[0]["allowedVersions"].strip("/"))
    assert allowed.fullmatch("17.9.38")
    assert not allowed.fullmatch("17.9.38-development")
