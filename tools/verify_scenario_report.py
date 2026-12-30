# SPDX-License-Identifier: Apache-2.0
"""Verify MuJoCo origin scenario report artifacts, MCAP logs, videos, and evaluator set."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

MCAP_MAGIC = b"\x89MCAP0\r\n"
WEBM_EBML_MAGIC = b"\x1a\x45\xdf\xa3"
OP_HEADER = 0x01
OP_FOOTER = 0x02
OP_MESSAGE = 0x05
OP_CHUNK = 0x06
MAX_CHUNK_BYTES = 64 * 1024 * 1024

REQUIRED_EVALUATORS = frozenset({"livingproof-run-integrity", "livingproof-scenario"})
WHEEL_VERSION_RE = re.compile(r"^livingproof_sim_mujoco-([^-]+)-.*\.whl$")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
RUN_ID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


@dataclass(frozen=True)
class McapSummary:
    path: Path
    message_count: int
    first_log_time_ns: int
    last_log_time_ns: int
    pose_samples: int


@dataclass(frozen=True)
class RunCheck:
    label: str
    run_id: str
    scenario_id: str
    verdict: str
    evaluator_ids: tuple[str, ...]
    mcap_summaries: tuple[McapSummary, ...]
    videos: tuple[tuple[str, int], ...]
    simulator_version: str


def _md_code(value: str) -> str:
    """Format a value safely inside a Markdown table inline-code cell."""
    cleaned = str(value).replace("\r", " ").replace("\n", " ").replace("|", "\\|").replace("`", "'")
    return f"`{cleaned}`"


def _read_u32(buf: memoryview, offset: int) -> tuple[int, int]:
    if offset + 4 > len(buf):
        raise ValueError("unexpected EOF reading uint32")
    return struct.unpack_from("<I", buf, offset)[0], offset + 4


def _read_u64(buf: memoryview, offset: int) -> tuple[int, int]:
    if offset + 8 > len(buf):
        raise ValueError("unexpected EOF reading uint64")
    return struct.unpack_from("<Q", buf, offset)[0], offset + 8


def _read_string(buf: memoryview, offset: int) -> tuple[str, int]:
    length, offset = _read_u32(buf, offset)
    if offset + length > len(buf):
        raise ValueError("unexpected EOF reading MCAP string")
    raw = bytes(buf[offset : offset + length])
    return raw.decode("utf-8"), offset + length


def _decompress_chunk(compression: str, payload: bytes, expected_size: int) -> bytes:
    if expected_size > MAX_CHUNK_BYTES:
        raise ValueError(
            f"MCAP chunk uncompressed size {expected_size} exceeds limit {MAX_CHUNK_BYTES}"
        )
    if compression == "":
        return payload
    if compression == "zstd":
        try:
            import zstandard  # type: ignore[import-not-found]
        except ImportError:
            zstd_bin = shutil.which("zstd") or shutil.which("unzstd")
            if not zstd_bin:
                raise ValueError(
                    "MCAP chunk uses zstd compression, but neither zstandard nor zstd CLI is available"
                ) from None
            proc = subprocess.run(
                [zstd_bin, "-d", "-c"],
                input=payload,
                capture_output=True,
                check=False,
            )
            if proc.returncode != 0:
                detail = proc.stderr.decode("utf-8", errors="replace").strip()
                raise ValueError(f"zstd decompression failed: {detail}") from None
            if len(proc.stdout) > MAX_CHUNK_BYTES:
                raise ValueError(
                    f"MCAP chunk decompressed size {len(proc.stdout)} exceeds limit {MAX_CHUNK_BYTES}"
                )
            return proc.stdout
        decompressor = zstandard.ZstdDecompressor()
        with decompressor.stream_reader(payload) as reader:
            data = reader.read(MAX_CHUNK_BYTES + 1)
        if len(data) > MAX_CHUNK_BYTES:
            raise ValueError(f"MCAP chunk decompressed size exceeds limit {MAX_CHUNK_BYTES}")
        return data
    raise ValueError(f"unsupported MCAP chunk compression {compression!r}")


def _record_pose_sample(payload: bytes, stats: dict[str, int | None]) -> None:
    try:
        doc = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return
    if not isinstance(doc, dict):
        return
    values = doc.get("values")
    if not isinstance(values, dict):
        return
    base_pose = values.get("base_pose")
    if not isinstance(base_pose, dict):
        return
    pos = base_pose.get("position")
    if (
        isinstance(pos, list)
        and len(pos) >= 3
        and all(
            isinstance(coord, (int, float)) and not isinstance(coord, bool) and math.isfinite(coord)
            for coord in pos[:3]
        )
    ):
        stats["pose_samples"] = int(stats["pose_samples"] or 0) + 1


def _parse_message_records(
    buf: memoryview,
    last_time_by_channel: dict[int, int],
    stats: dict[str, int | None],
) -> None:
    offset = 0
    end = len(buf)
    while offset < end:
        if offset + 9 > end:
            raise ValueError("truncated record header inside MCAP chunk")
        opcode = buf[offset]
        length = struct.unpack_from("<Q", buf, offset + 1)[0]
        body_start = offset + 9
        body_end = body_start + length
        if body_end > end:
            raise ValueError("truncated record body inside MCAP chunk")
        if opcode == OP_MESSAGE:
            if length < 22:
                raise ValueError("truncated MCAP message record")
            channel_id, _sequence, log_time, _publish_time = struct.unpack_from(
                "<HIQQ", buf, body_start
            )
            prev = last_time_by_channel.get(channel_id)
            if prev is not None and log_time < prev:
                raise ValueError(
                    f"MCAP channel {channel_id} log_time decreased ({prev} -> {log_time})"
                )
            last_time_by_channel[channel_id] = log_time
            stats["count"] = int(stats["count"] or 0) + 1
            if stats["min_time"] is None or log_time < stats["min_time"]:
                stats["min_time"] = log_time
            if stats["max_time"] is None or log_time > stats["max_time"]:
                stats["max_time"] = log_time
            _record_pose_sample(bytes(buf[body_start + 22 : body_end]), stats)
        offset = body_end


def verify_mcap_file(path: Path) -> McapSummary:
    """Open an MCAP file, parse its records, and confirm time-ordered messages."""
    if not path.is_file():
        raise ValueError(f"observation MCAP not found at {path}")
    data = path.read_bytes()
    if len(data) < 2 * len(MCAP_MAGIC):
        raise ValueError(f"observation MCAP {path.name} is too small ({len(data)} bytes)")
    if not data.startswith(MCAP_MAGIC) or not data.endswith(MCAP_MAGIC):
        raise ValueError(f"observation MCAP {path.name} has invalid MCAP magic bytes")

    view = memoryview(data)
    offset = len(MCAP_MAGIC)
    end = len(data) - len(MCAP_MAGIC)
    saw_header = False
    saw_footer = False
    last_time_by_channel: dict[int, int] = {}
    stats: dict[str, int | None] = {
        "count": 0,
        "min_time": None,
        "max_time": None,
        "pose_samples": 0,
    }

    while offset < end:
        if offset + 9 > end:
            raise ValueError(f"observation MCAP {path.name} has truncated record header")
        opcode = view[offset]
        length = struct.unpack_from("<Q", view, offset + 1)[0]
        body_start = offset + 9
        body_end = body_start + length
        if body_end > end:
            raise ValueError(f"observation MCAP {path.name} has truncated record body")
        body = view[body_start:body_end]

        if opcode == OP_HEADER:
            saw_header = True
        elif opcode == OP_FOOTER:
            saw_footer = True
        elif opcode == OP_MESSAGE:
            _parse_message_records(view[offset:body_end], last_time_by_channel, stats)
        elif opcode == OP_CHUNK:
            pos = 0
            _msg_start, pos = _read_u64(body, pos)
            _msg_end, pos = _read_u64(body, pos)
            uncompressed_size, pos = _read_u64(body, pos)
            uncompressed_crc, pos = _read_u32(body, pos)
            compression, pos = _read_string(body, pos)
            records_len, pos = _read_u64(body, pos)
            if pos + records_len != len(body):
                raise ValueError(f"observation MCAP {path.name} chunk payload length mismatch")
            raw_records = _decompress_chunk(
                compression, bytes(body[pos : pos + records_len]), uncompressed_size
            )
            if len(raw_records) != uncompressed_size:
                raise ValueError(
                    f"observation MCAP {path.name} chunk uncompressed size mismatch "
                    f"({len(raw_records)} != {uncompressed_size})"
                )
            if uncompressed_crc != 0:
                actual_crc = zlib.crc32(raw_records) & 0xFFFFFFFF
                if actual_crc != uncompressed_crc:
                    raise ValueError(
                        f"observation MCAP {path.name} chunk CRC32 mismatch "
                        f"({actual_crc:#x} != {uncompressed_crc:#x})"
                    )
            _parse_message_records(memoryview(raw_records), last_time_by_channel, stats)
        offset = body_end

    if not saw_header or not saw_footer:
        raise ValueError(f"observation MCAP {path.name} missing header or footer record")
    count = int(stats["count"] or 0)
    min_time = stats["min_time"]
    max_time = stats["max_time"]
    if count < 2 or min_time is None or max_time is None:
        raise ValueError(f"observation MCAP {path.name} has fewer than 2 messages ({count})")
    if max_time <= min_time:
        raise ValueError(
            f"observation MCAP {path.name} message timestamps do not increase "
            f"({min_time} -> {max_time})"
        )
    return McapSummary(
        path=path,
        message_count=count,
        first_log_time_ns=min_time,
        last_log_time_ns=max_time,
        pose_samples=int(stats["pose_samples"] or 0),
    )


def verify_webm_file(path: Path, expected_size: int | None) -> int:
    """Confirm a WebM replay artifact exists, is non-empty, and starts with an EBML header."""
    if not path.is_file():
        raise ValueError(f"video replay not found at {path}")
    size = path.stat().st_size
    if size <= len(WEBM_EBML_MAGIC):
        raise ValueError(f"video replay {path.name} is too small ({size} bytes)")
    if expected_size is not None and size != expected_size:
        raise ValueError(
            f"video replay {path.name} size mismatch (disk={size}, manifest={expected_size})"
        )
    with path.open("rb") as handle:
        header = handle.read(len(WEBM_EBML_MAGIC))
    if header != WEBM_EBML_MAGIC:
        raise ValueError(f"video replay {path.name} does not start with a WebM EBML header")
    return size


def wheel_version(wheel_name: str) -> str | None:
    """Extract the PEP 440 version string from a livingproof-sim-mujoco wheel filename."""
    cleaned = wheel_name.strip()
    if not cleaned or "," in cleaned or "/" in cleaned or "\\" in cleaned:
        return None
    match = WHEEL_VERSION_RE.match(cleaned)
    return match.group(1) if match else None


def _parse_expected_runs(env: dict[str, str]) -> list[tuple[str, str, str]]:
    """Return [(label, outcome, run_id)] parsed from EXPECTED_RUNS JSON."""
    raw = env.get("EXPECTED_RUNS") or ""
    if not raw:
        return []
    try:
        items = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"EXPECTED_RUNS is not valid JSON: {exc}") from exc
    if not isinstance(items, list) or not items:
        raise ValueError("EXPECTED_RUNS must be a non-empty JSON array.")
    parsed: list[tuple[str, str, str]] = []
    seen_labels: set[str] = set()
    seen_run_ids: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            raise TypeError(f"EXPECTED_RUNS entry must be an object, got {item!r}.")
        raw_label = item.get("label")
        raw_outcome = item.get("outcome")
        raw_run_id = item.get("run_id")
        if not isinstance(raw_label, str) or not raw_label.strip():
            raise ValueError(f"EXPECTED_RUNS entry must have a non-empty string label: {item!r}.")
        if not isinstance(raw_outcome, str):
            raise TypeError(f"EXPECTED_RUNS outcome must be a string for {raw_label!r}.")
        if not isinstance(raw_run_id, str):
            raise TypeError(f"EXPECTED_RUNS run_id must be a string for {raw_label!r}.")
        label = raw_label.strip()
        outcome = raw_outcome.strip()
        run_id = raw_run_id.strip()
        if label in seen_labels:
            raise ValueError(f"Duplicate EXPECTED_RUNS label {label!r}.")
        seen_labels.add(label)
        if run_id:
            if not RUN_ID_RE.fullmatch(run_id):
                raise ValueError(f"Invalid run_id {run_id!r} for {label!r} (expected UUID).")
            if run_id in seen_run_ids:
                raise ValueError(f"Duplicate EXPECTED_RUNS run_id {run_id!r}.")
            seen_run_ids.add(run_id)
        parsed.append((label, outcome, run_id))
    return parsed


def _check_safe_rel_path(base: Path, rel_path: str) -> Path:
    rel = Path(rel_path)
    if not rel_path or rel.is_absolute() or ".." in rel.parts or "\\" in rel_path:
        raise ValueError(f"unsafe relative artifact path {rel_path!r}")
    resolved_base = base.resolve()
    candidate = resolved_base / rel
    current = resolved_base
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"refusing symlink path component in {rel_path!r}")
    target = candidate.resolve()
    if resolved_base not in target.parents:
        raise ValueError(f"artifact path escapes folder: {rel_path!r}")
    return target


def _load_json_object(path: Path, description: str) -> dict[str, object]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise TypeError(f"{description} must be a JSON object.")
    return doc


def _verify_evaluators(label: str, raw_evaluators: object, errors: list[str]) -> tuple[str, ...]:
    if not isinstance(raw_evaluators, list):
        errors.append(f"{label}: expected 'evaluators' list in run.json.")
        return ()
    seen: list[str] = []
    seen_set: set[str] = set()
    for item in raw_evaluators:
        if not isinstance(item, dict):
            errors.append(f"{label}: evaluator entry must be an object, got {item!r}.")
            continue
        eid = item.get("id")
        if not isinstance(eid, str) or not eid:
            errors.append(f"{label}: evaluator entry missing string id: {item!r}.")
            continue
        if eid in seen_set:
            errors.append(f"{label}: duplicate evaluator entry {eid!r}.")
            continue
        seen_set.add(eid)
        seen.append(eid)
    if seen_set != REQUIRED_EVALUATORS:
        errors.append(
            f"{label}: expected evaluators {sorted(REQUIRED_EVALUATORS)}, got {sorted(seen)}."
        )
    return tuple(sorted(seen))


def _verify_single_run(
    label: str,
    run_id: str,
    runs_dir: Path,
    *,
    expected_robot: str,
    expected_commit: str,
    expected_wheel_version: str | None,
    errors: list[str],
) -> RunCheck | None:
    try:
        run_json_path = _check_safe_rel_path(runs_dir, f"{run_id}/run.json")
    except ValueError as exc:
        errors.append(f"{label}: {exc}")
        return None
    if not run_json_path.is_file():
        errors.append(f"Report missing per-run data at {run_json_path} ({label}).")
        return None
    try:
        run_doc = _load_json_object(run_json_path, f"run.json ({label})")
    except (OSError, json.JSONDecodeError, TypeError) as exc:
        errors.append(f"Per-run run.json could not be parsed for {label}: {exc}")
        return None

    provenance = run_doc.get("provenance")
    if not isinstance(provenance, dict):
        errors.append(f"{label}: expected 'provenance' object in run.json.")
        provenance = {}
    sim = provenance.get("simulator")
    if not isinstance(sim, dict):
        errors.append(f"{label}: expected 'provenance.simulator' object in run.json.")
        sim = {}
    if sim.get("name") != "mujoco":
        errors.append(f"{label}: expected provenance.simulator.name == 'mujoco', got {sim!r}.")
    sim_version = str(sim.get("version") or "")
    if expected_wheel_version and sim_version != expected_wheel_version:
        errors.append(
            f"{label}: expected provenance.simulator.version == {expected_wheel_version!r}, "
            f"got {sim_version!r}."
        )
    robot = provenance.get("robot")
    if not isinstance(robot, dict):
        errors.append(f"{label}: expected 'provenance.robot' object in run.json.")
        robot = {}
    if robot.get("name") != expected_robot:
        errors.append(
            f"{label}: expected provenance.robot.name == {expected_robot!r}, got {robot!r}."
        )
    if expected_commit and provenance.get("commit") != expected_commit:
        errors.append(
            f"{label}: expected provenance.commit == {expected_commit!r}, "
            f"got {provenance.get('commit')!r}."
        )

    eval_ids = _verify_evaluators(label, run_doc.get("evaluators"), errors)

    artifacts = run_doc.get("artifacts")
    if not isinstance(artifacts, list):
        errors.append(f"{label}: expected 'artifacts' list in run.json.")
        artifacts = []

    mcap_summaries: list[McapSummary] = []
    obs_items = [
        item
        for item in artifacts
        if isinstance(item, dict)
        and item.get("role") == "observation"
        and isinstance(item.get("path"), str)
        and (item["path"].endswith(".mcap") or item.get("media_type") == "application/x-mcap")
    ]
    if not obs_items:
        errors.append(f"{label}: report missing observation MCAP artifact.")
    for item in obs_items:
        try:
            obs_path = _check_safe_rel_path(run_json_path.parent, item["path"])
            mcap_summaries.append(verify_mcap_file(obs_path))
        except ValueError as exc:
            errors.append(f"{label}: {exc}")
    if mcap_summaries and not any(item.pose_samples > 0 for item in mcap_summaries):
        errors.append(f"{label}: observation MCAPs contain no finite simulator base_pose samples.")

    videos: list[tuple[str, int]] = []
    video_items = [
        item
        for item in artifacts
        if isinstance(item, dict)
        and item.get("role") == "video"
        and isinstance(item.get("path"), str)
        and item["path"].endswith(".webm")
    ]
    if not video_items:
        errors.append(f"{label}: report missing WebM video replay artifact.")
    for item in video_items:
        raw_size = item.get("size_bytes")
        expected_size: int | None = None
        if "size_bytes" in item and raw_size is not None:
            if not isinstance(raw_size, int) or isinstance(raw_size, bool) or raw_size < 0:
                errors.append(
                    f"{label}: invalid size_bytes {raw_size!r} for video {item['path']!r}."
                )
                continue
            expected_size = raw_size
        try:
            vid_path = _check_safe_rel_path(run_json_path.parent, item["path"])
            actual_size = verify_webm_file(vid_path, expected_size)
            videos.append((item["path"], actual_size))
        except ValueError as exc:
            errors.append(f"{label}: {exc}")

    scenario = run_doc.get("scenario")
    scenario_dict = scenario if isinstance(scenario, dict) else {}
    scenario_label = (
        f"{scenario_dict.get('id')}@{scenario_dict.get('version')}"
        if scenario_dict.get("id") and scenario_dict.get("version")
        else label
    )
    return RunCheck(
        label=label,
        run_id=run_id,
        scenario_id=scenario_label,
        verdict=str(run_doc.get("verdict") or "none"),
        evaluator_ids=eval_ids,
        mcap_summaries=tuple(mcap_summaries),
        videos=tuple(videos),
        simulator_version=sim_version,
    )


def verify_report(env: dict[str, str]) -> tuple[list[str], str]:
    """Verify assembled MuJoCo origin scenario report artifacts and return (errors, summary)."""
    errors: list[str] = []
    expected_robot = (env.get("EXPECTED_ROBOT") or "go1").strip()
    expected_commit = (env.get("EXPECTED_COMMIT") or "").strip()
    wheel_name = (env.get("WHEEL_NAME") or "").strip()
    expected_wheel_version = wheel_version(wheel_name)
    report_dir_raw = env.get("REPORT_DIR") or ""
    report_dir = Path(report_dir_raw) if report_dir_raw else None

    if not expected_commit or not SHA_RE.fullmatch(expected_commit):
        errors.append(f"EXPECTED_COMMIT must be a 40-char lowercase SHA, got {expected_commit!r}.")
    if not wheel_name or expected_wheel_version is None:
        errors.append(
            f"WHEEL_NAME must match a livingproof-sim-mujoco wheel filename, got {wheel_name!r}."
        )

    try:
        expected_runs = _parse_expected_runs(env)
    except (ValueError, TypeError) as exc:
        errors.append(str(exc))
        expected_runs = []

    if not expected_runs:
        errors.append("No expected scenario runs were supplied in EXPECTED_RUNS.")

    for label, outcome, run_id in expected_runs:
        if outcome != "success":
            errors.append(
                f"verify-action outcome for {label!r} was {outcome!r}, expected 'success'."
            )
        if not run_id:
            errors.append(f"verify-action did not produce a run_id for {label!r}.")

    expected_run_ids = {run_id for _label, _outcome, run_id in expected_runs if run_id}
    index_ids: set[str] = set()
    checks: list[RunCheck] = []

    if report_dir is None or not report_dir.is_dir():
        errors.append(f"Report directory not found at {report_dir_raw!r}.")
    else:
        resolved_report_dir = report_dir.resolve()
        for name in ("index.html", "index.json", ".nojekyll"):
            try:
                path = _check_safe_rel_path(resolved_report_dir, name)
            except ValueError as exc:
                errors.append(f"Report {name} rejected: {exc}")
                continue
            if not path.is_file():
                errors.append(f"Report missing {name} at {path}.")

        try:
            index_html_path = _check_safe_rel_path(resolved_report_dir, "index.html")
        except ValueError:
            index_html_path = None
        if index_html_path is not None and index_html_path.is_file():
            html = index_html_path.read_text(encoding="utf-8")
            for marker in ("runs-list", "run-detail"):
                if marker not in html:
                    errors.append(f"Report index.html missing expected viewer marker {marker!r}.")

        try:
            index_json_path = _check_safe_rel_path(resolved_report_dir, "index.json")
        except ValueError:
            index_json_path = None
        if index_json_path is not None and index_json_path.is_file():
            try:
                index_doc = _load_json_object(index_json_path, "index.json")
            except (OSError, json.JSONDecodeError, TypeError) as exc:
                errors.append(f"Report index.json could not be parsed: {exc}")
            else:
                runs = index_doc.get("runs")
                if not isinstance(runs, list):
                    errors.append("Report index.json missing 'runs' list.")
                else:
                    seen_ids: set[str] = set()
                    for entry in runs:
                        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
                            errors.append(f"Report index.json has invalid run entry: {entry!r}.")
                            continue
                        rid = entry["id"]
                        if rid in seen_ids:
                            errors.append(f"Report index.json has duplicate run id {rid!r}.")
                        seen_ids.add(rid)
                    index_ids = seen_ids
                    if expected_run_ids and index_ids != expected_run_ids:
                        extra = sorted(index_ids - expected_run_ids)
                        missing = sorted(expected_run_ids - index_ids)
                        if missing:
                            errors.append(f"Report index.json missing run(s): {missing}.")
                        if extra:
                            errors.append(f"Report index.json contains unexpected run(s): {extra}.")

        try:
            views_path = _check_safe_rel_path(resolved_report_dir, "evaluators/views.json")
        except ValueError as exc:
            errors.append(f"Evaluator views manifest rejected: {exc}")
            views_path = None
        if views_path is not None:
            if not views_path.is_file():
                errors.append(f"Report missing evaluator views manifest at {views_path}.")
            else:
                try:
                    views_doc = _load_json_object(views_path, "evaluators/views.json")
                except (OSError, json.JSONDecodeError, TypeError) as exc:
                    errors.append(f"Evaluator views manifest could not be parsed: {exc}")
                else:
                    listed = views_doc.get("views")
                    view_ids = set(listed) if isinstance(listed, dict) else set()
                    if view_ids != REQUIRED_EVALUATORS:
                        errors.append(
                            f"Expected evaluator views {sorted(REQUIRED_EVALUATORS)}, "
                            f"got {sorted(view_ids)}."
                        )

        runs_dir = resolved_report_dir / "runs"
        if runs_dir.is_symlink():
            errors.append("Report runs directory must not be a symlink.")
        elif runs_dir.is_dir() and expected_run_ids:
            actual_run_dirs = {entry.name for entry in runs_dir.iterdir()}
            unexpected_dirs = sorted(actual_run_dirs - expected_run_ids)
            if unexpected_dirs:
                errors.append(f"Report runs/ contains unexpected entries: {unexpected_dirs}.")

        if not runs_dir.is_symlink():
            for label, _outcome, run_id in expected_runs:
                if not run_id:
                    continue
                check = _verify_single_run(
                    label,
                    run_id,
                    runs_dir,
                    expected_robot=expected_robot,
                    expected_commit=expected_commit,
                    expected_wheel_version=expected_wheel_version,
                    errors=errors,
                )
                if check is not None:
                    checks.append(check)

    summary_lines = [
        "### MuJoCo origin scenario verification",
        "",
        f"- Base image: {_md_code(env.get('IMAGE_REF', ''))}",
        f"- Overlaid wheel: {_md_code(wheel_name)} (sha256: {_md_code(env.get('WHEEL_SHA256', ''))})",
        f"- Verifier version: {_md_code(env.get('VERIFIER_VERSION', ''))}",
        f"- Robot: {_md_code(expected_robot)}",
        f"- Evaluators allowed: {_md_code(', '.join(sorted(REQUIRED_EVALUATORS)))}",
        f"- Results artifact ID: {_md_code(env.get('RESULTS_ARTIFACT_ID', ''))}",
        f"- Report artifact: {_md_code(env.get('REPORT_ARTIFACT', ''))}",
        "",
    ]
    if checks:
        summary_lines.extend(
            [
                "| Scenario | Run ID | Verdict | MuJoCo | Evaluators | MCAPs | Video replay |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for check in checks:
            mcaps = ", ".join(
                f"{m.path.name} ({m.message_count} msgs)" for m in check.mcap_summaries
            )
            vids = ", ".join(f"{p} ({s} B)" for p, s in check.videos)
            summary_lines.append(
                f"| {_md_code(check.scenario_id)} | {_md_code(check.run_id)} | "
                f"{_md_code(check.verdict)} | {_md_code(check.simulator_version)} | "
                f"{_md_code(', '.join(check.evaluator_ids))} | "
                f"{_md_code(mcaps or 'none')} | {_md_code(vids or 'none')} |"
            )
    if errors:
        summary_lines.append("")
        summary_lines.append("#### Failures")
        summary_lines.extend(f"- {err}" for err in errors)
    return errors, "\n".join(summary_lines) + "\n"


def main() -> int:
    errors, summary = verify_report(dict(os.environ))
    print(summary, end="")
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as handle:
            handle.write(summary)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
