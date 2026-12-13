# SPDX-License-Identifier: Apache-2.0
"""The optional trial screencast (#395): a playable WebM in media_dir, without changing the trial.

CI runs this module with MUJOCO_GL=osmesa, the renderer the livingproof image uses.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest
from world_fixtures import spec

from livingproof_sim import EndRequest, EndTrial, validate_values
from livingproof_sim_mujoco import screencast
from livingproof_sim_mujoco.simulator import MujocoSimulator

OPEN = "hallway-open/0.1.0/world.json"
ROBOT_XML = """\
<mujoco model="test-body">
  <worldbody>
    <body name="base" pos="-1.5 0.25 0.6">
      <joint name="lift" type="slide" axis="0 0 1"/>
      <geom name="base-geom" type="sphere" size="0.1" mass="1"/>
      <site name="imu"/>
    </body>
  </worldbody>
  <sensor>
    <gyro name="imu-gyro" site="imu"/>
  </sensor>
  <actuator>
    <motor name="lift-act" joint="lift" gear="1"/>
  </actuator>
</mujoco>
"""


# livingproof-sim's setup schema requires trial, world and robot (#30).
BASE = {"trial": "test-trial", "robot": None}


def _world():
    document, digest = spec(OPEN)
    return {"spec": document, "sha256": digest}


def _model(tmp_path: Path) -> dict:
    path = tmp_path / "robot.xml"
    path.write_text(ROBOT_XML)
    return {
        "format": "mjcf",
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "base_body": "base",
        "keyframe": None,
        "actuators": ["lift-act"],
        "sensors": ["imu-gyro"],
        "control_dt_s": 0.02,
    }


class _Robot:
    def __init__(self, model, end_at=None):
        self._model = model
        self._end_at = end_at
        self.calls = 0

    def model(self):
        return self

    def to_config(self):
        return dict(self._model)

    def control(self, sensors, command):
        self.calls += 1
        if self.calls == self._end_at:
            raise EndTrial(EndRequest(reason="left-world", tick=self.calls))
        return {"lift-act": 4.0 if self.calls % 20 < 10 else -4.0}


def _dump(observations) -> list[dict]:
    return [{"step": o.step, "time_s": o.time_s, "values": o.values} for o in observations]


def _run_robot(tmp_path: Path, media_dir: Path | None, steps: int = 40):
    sim = MujocoSimulator()
    config = {**BASE, "world": _world(), "robot_model": _model(tmp_path)}
    if media_dir is not None:
        config["media_dir"] = str(media_dir)
    sim.setup(config)
    try:
        return sim.run_with_robot(
            {"name": "walk-trial", "steps": steps, "command": {}}, _Robot(_model(tmp_path))
        )
    finally:
        sim.stop()


def _decode(path: Path) -> list:
    import av

    with av.open(str(path)) as container:
        (stream,) = container.streams.video
        assert stream.codec_context.name == "vp9"
        return [frame for frame in container.decode(stream)]


def test_no_media_dir_records_no_media(tmp_path):
    observations = _run_robot(tmp_path, None, steps=5)
    assert all("media" not in o.values for o in observations)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["robot.xml"]


def test_recording_does_not_change_the_observations(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    plain = _run_robot(tmp_path, None)
    recorded = _run_robot(tmp_path, media)
    reference = recorded[-1].values.pop("media")
    assert json.dumps(_dump(recorded), sort_keys=True) == json.dumps(_dump(plain), sort_keys=True)
    assert [item["path"] for item in reference] == ["walk-trial.webm"]


def test_open_loop_screencast_is_a_playable_webm_referenced_with_its_sha256(tmp_path):
    from PIL import ImageChops

    media = tmp_path / "media"
    media.mkdir()
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world(), "media_dir": str(media)})
    observations = sim.run({"name": "probe-trial", "steps": 30})
    sim.stop()
    (reference,) = observations[-1].values["media"]
    for observation in observations:  # the reference is valid livingproof-sim values
        validate_values(observation.values)
    video = media / "probe-trial.webm"
    assert sorted(p.name for p in media.iterdir()) == ["probe-trial.webm"]
    assert reference == {
        "role": "video",
        "path": "probe-trial.webm",
        "media_type": "video/webm",
        "codec": "vp9",
        "sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
        "bytes": video.stat().st_size,
        "width": 640,
        "height": 480,
        # 0.6 s of simulation at 25 frames a second, first frame at 0 s.
        "frames": 16,
        "duration_s": 0.6,
    }
    frames = _decode(video)
    assert len(frames) == 16
    assert {(f.width, f.height) for f in frames} == {(640, 480)}
    # Frames carry simulation time, so the video plays at simulation speed.
    assert [round(float(f.time), 3) for f in frames] == [round(i * 0.04, 3) for i in range(16)]
    first, last = frames[0].to_image(), frames[-1].to_image()
    assert ImageChops.difference(first, last).getbbox() is not None


def test_an_ended_trial_returns_its_observations_and_a_finished_video(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world(), "robot_model": _model(tmp_path), "media_dir": str(media)})
    observations = sim.run_with_robot(
        {"name": "ended", "steps": 40}, _Robot(_model(tmp_path), end_at=11)
    )
    sim.stop()
    assert [o.step for o in observations] == list(range(11))
    assert all("media" not in o.values for o in observations[:-1])
    validate_values(observations[-1].values)
    (entry,) = observations[-1].values["media"]
    assert entry["path"] == "ended.webm"
    assert sorted(p.name for p in media.iterdir()) == ["ended.webm"]
    video = media / "ended.webm"
    assert entry["sha256"] == hashlib.sha256(video.read_bytes()).hexdigest()
    assert entry["frames"] == len(_decode(video)) == 6


def test_media_without_pyav_fails_naming_the_extra(tmp_path, monkeypatch):
    media = tmp_path / "media"
    media.mkdir()
    monkeypatch.setitem(sys.modules, "av", None)
    sim = MujocoSimulator()
    with pytest.raises(RuntimeError, match=r"livingproof-sim-mujoco\[media\]") as raised:
        sim.setup({**BASE, "world": _world(), "media_dir": str(media)})
    assert "--no-media" in str(raised.value)
    with pytest.raises(RuntimeError, match="setup"):
        sim.run({"steps": 1})


@pytest.mark.parametrize("bad", ["", 3, "missing"])
def test_media_dir_must_be_an_existing_directory(tmp_path, bad):
    value = str(tmp_path / bad) if bad == "missing" else bad
    with pytest.raises(ValueError, match="media_dir"):
        MujocoSimulator().setup({**BASE, "world": _world(), "media_dir": value})


@pytest.mark.parametrize(
    "name", ["walk hallway", "walk+hallway", "_walk", "../escape", "a/b", ".hidden", ""]
)
def test_any_trial_name_records_a_video_under_a_safe_file_name(tmp_path, name):
    media = tmp_path / "media"
    media.mkdir()
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world(), "media_dir": str(media)})
    observations = sim.run({"name": name, "steps": 1})
    expected = screencast.file_name({"name": name})
    assert [p.name for p in media.iterdir()] == [expected]
    assert observations[-1].values["media"][0]["path"] == expected
    assert not (tmp_path / "escape.webm").exists()


def test_safe_names_keep_their_file_name_and_others_get_a_cleaned_stem_and_hash():
    assert screencast.file_name({"name": "walk-hallway"}) == "walk-hallway.webm"
    assert screencast.file_name({"name": "WalkHallway.v2"}) == "WalkHallway.v2.webm"
    assert screencast.file_name({}) == "trial.webm"
    names = ["walk hallway", "walk+hallway", "walk  hallway", "walk/hallway"]
    files = [screencast.file_name({"name": n}) for n in names]
    for name, file in zip(names, files, strict=True):
        digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
        assert file == f"walk-hallway-{digest}.webm"
    assert len(set(files)) == len(names)
    assert screencast.file_name({"name": "_walk"}).startswith("walk-")
    assert screencast.file_name({"name": "../.."}).startswith("trial-")
    long = screencast.file_name({"name": "x y" * 200})
    assert len(long) <= 100 + len("-12345678.webm")


def test_without_media_dir_pyav_is_not_needed(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "av", None)
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world()})
    observations = sim.run({"name": "plain", "steps": 2})
    assert "media" not in observations[-1].values


def test_frames_carry_simulation_time_for_a_slow_control_period(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    model = {**_model(tmp_path), "control_dt_s": 0.1}
    sim = MujocoSimulator()
    sim.setup({**BASE, "world": _world(), "robot_model": model, "media_dir": str(media)})
    observations = sim.run_with_robot({"name": "slow", "steps": 10}, _Robot(model))
    sim.stop()
    assert observations[-1].values["media"][0]["duration_s"] == 1.0
    frames = _decode(media / "slow.webm")
    assert [round(float(f.time), 3) for f in frames] == [round(i * 0.1, 3) for i in range(11)]
