# SPDX-License-Identifier: Apache-2.0
"""Optional trial screencast: offscreen MuJoCo frames encoded as a WebM (VP9) video.

The simulator records a screencast only when its setup config names a ``media_dir``.
Frames are rendered from a scratch copy of the trial's ``MjData``, so rendering never
changes the simulated state or the observations. Each frame is stamped with its
simulation time, so the video plays at simulation speed whatever the control period.

Encoding needs PyAV, which is in the optional ``media`` extra
(``livingproof-sim-mujoco[media]``). It is imported only when media is requested.
"""

from __future__ import annotations

import hashlib
import os
import re
from fractions import Fraction
from pathlib import Path
from typing import Any

import mujoco

FPS = 25
WIDTH = 640
HEIGHT = 480
MEDIA_TYPE = "video/webm"
CODEC = "vp9"
_ENCODER = "libvpx-vp9"
# Real-time VP9 settings: CPU encoding keeps up with OSMesa rendering on CI runners.
_ENCODER_OPTIONS = {"deadline": "realtime", "cpu-used": "8", "row-mt": "1", "crf": "34", "b": "0"}
_TIME_BASE = Fraction(1, 1000)
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_UNSAFE_RUN = re.compile(r"[^A-Za-z0-9._-]+")
_STEM_CHARS = 100
MISSING_ENCODER = (
    "trial media was requested (setup config 'media_dir') but PyAV is not installed. "
    "Install livingproof-sim-mujoco[media] to record the screencast, or turn media off "
    "(livingproof-verifier --no-media, or leave 'media_dir' out of the setup config)."
)


def require_encoder() -> Any:
    """Return the ``av`` module, or raise a RuntimeError naming the ``media`` extra."""
    try:
        import av
    except ImportError as exc:
        raise RuntimeError(MISSING_ENCODER) from exc
    return av


def media_dir(raw: Any) -> Path | None:
    """The setup config's ``media_dir``: ``None`` (no media) or an existing directory."""
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw:
        raise ValueError("setup config 'media_dir' must be a directory path.")
    path = Path(raw)
    if not path.is_dir():
        raise ValueError(f"setup config 'media_dir' {raw!r} is not a directory.")
    require_encoder()
    return path


def file_name(trial: Any) -> str:
    """A plain file name in ``media_dir`` for the trial's screencast, never a path.

    A name that is already a safe file name gives ``<name>.webm``. Any other name is never
    refused: each run of unsafe characters becomes ``-``, leading and trailing ``.``, ``_`` and
    ``-`` are dropped, and the first 8 hex digits of the name's SHA-256 are appended, so
    ``walk hallway`` gives ``walk-hallway-<hash>.webm`` and two names that clean up the same
    still get different files.
    """
    name = str(trial.get("name", "trial"))
    if _SAFE_NAME.fullmatch(name):
        return f"{name}.webm"
    stem = _UNSAFE_RUN.sub("-", name)[:_STEM_CHARS].strip("._-") or "trial"
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
    return f"{stem}-{digest}.webm"


class Screencast:
    """Render and encode one trial: ``capture`` after each period, then ``finish`` or ``abort``."""

    def __init__(self, model: mujoco.MjModel, directory: Path, name: str, body: str) -> None:
        av = require_encoder()
        self._av = av
        self._model = model
        self._directory = directory
        self.name = name
        self.frames = 0
        self._last_pts = -1
        self._partial = directory / f".{name}.partial"
        self._scratch = mujoco.MjData(model)
        # The offscreen buffer is a visual setting; it does not touch the dynamics.
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), WIDTH)
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), HEIGHT)
        self._camera = mujoco.MjvCamera()
        self._camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self._camera.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
        self._camera.distance = 3.5
        self._camera.azimuth = 135.0
        self._camera.elevation = -20.0
        self._renderer = None
        self._container = None
        self._stream = None
        try:
            self._renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
            self._container = av.open(str(self._partial), mode="w", format="webm")
            stream = self._container.add_stream(_ENCODER, rate=FPS)
            stream.width = WIDTH
            stream.height = HEIGHT
            stream.pix_fmt = "yuv420p"
            stream.codec_context.time_base = _TIME_BASE
            stream.options = dict(_ENCODER_OPTIONS)
            self._stream = stream
        except Exception as exc:
            self.abort()
            raise RuntimeError(
                f"cannot start the trial screencast: {exc}. Offscreen rendering needs "
                "MUJOCO_GL=osmesa or egl and its GL library."
            ) from exc

    def capture(self, data: mujoco.MjData) -> None:
        """Encode a frame once the simulation reaches the next frame time."""
        if float(data.time) + 1e-9 < self.frames / FPS:
            return
        pts = int(round(float(data.time) * 1000))
        if pts <= self._last_pts:
            return
        mujoco.mj_copyData(self._scratch, self._model, data)
        # mj_step leaves positions at the prior integration state; forward the copy only.
        mujoco.mj_forward(self._model, self._scratch)
        self._renderer.update_scene(self._scratch, camera=self._camera)
        frame = self._av.VideoFrame.from_ndarray(self._renderer.render(), format="rgb24")
        frame.pts = pts
        frame.time_base = _TIME_BASE
        for packet in self._stream.encode(frame):
            self._container.mux(packet)
        self.frames += 1
        self._last_pts = pts

    def finish(self) -> dict[str, Any]:
        """Close the file and return its reference for the run evidence."""
        for packet in self._stream.encode():
            self._container.mux(packet)
        self._container.close()
        self._container = None
        self._close_renderer()
        target = self._directory / self.name
        os.replace(self._partial, target)
        content = target.read_bytes()
        return {
            "role": "video",
            "path": self.name,
            "media_type": MEDIA_TYPE,
            "codec": CODEC,
            "sha256": hashlib.sha256(content).hexdigest(),
            "bytes": len(content),
            "width": WIDTH,
            "height": HEIGHT,
            "frames": self.frames,
            "duration_s": round(max(self._last_pts, 0) / 1000, 3),
        }

    def abort(self) -> None:
        """Release everything after a failed trial, keeping any frames already recorded."""
        container, self._container = self._container, None
        if container is not None:
            try:
                if self._stream is not None:
                    for packet in self._stream.encode():
                        container.mux(packet)
                container.close()
                if self.frames:
                    os.replace(self._partial, self._directory / self.name)
            except Exception:  # noqa: BLE001 - the trial's own error is the one to report
                pass
        self._close_renderer()
        self._partial.unlink(missing_ok=True)

    def _close_renderer(self) -> None:
        renderer, self._renderer = self._renderer, None
        if renderer is not None:
            renderer.close()
