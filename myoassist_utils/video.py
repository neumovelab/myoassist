"""Replay videos: each frame is encoded as soon as it is rendered, at the rollout's real-time rate.

The CO replays used to keep every frame in memory and encode them after the rollout (about 5.5 GB
for 1000 frames at 1920x960), at a fixed 100 fps while the reflex rollout steps at 50 Hz, so they
played at twice the speed. Streaming keeps memory constant and lets the ffmpeg process encode
while the simulation runs.
"""

from __future__ import annotations

import numpy as np


def realtime_fps(dt: float) -> float:
    """Frame rate that plays one frame per step of `dt` seconds in real time."""
    if dt <= 0:
        raise ValueError(f"step must be positive, got {dt}")
    return 1.0 / dt


def frame_stride(step_hz: float, fps: float | None = None) -> tuple[int, float]:
    """Steps between video frames and the resulting frame rate, for a video in real time.

    `fps` None keeps every step. Otherwise every k-th step is rendered, k the nearest whole
    ratio (at least 1), and the video plays at step_hz / k: rendering is most of the export
    time on an integrated GPU, so a lower rate is the way to a faster export.
    """
    if fps is None:
        return 1, step_hz
    if fps <= 0:
        raise ValueError(f"video fps must be positive, got {fps}")
    stride = max(1, round(step_hz / fps))
    return stride, step_hz / stride


def as_uint8(frame) -> np.ndarray:
    """An RGB frame as uint8 (a float frame in [0, 1] is scaled)."""
    arr = np.asarray(frame)
    if arr.dtype == np.uint8:
        return arr
    if arr.size and arr.max() <= 1.0:
        arr = arr * 255
    return arr.astype(np.uint8)


class VideoWriter:
    """H.264 MP4 writer (imageio-ffmpeg) that takes frames one at a time.

    Use as a context manager: the file is finalized on exit, also when the rollout raises.
    """

    def __init__(self, path: str, fps: float, quality: float = 9):
        import imageio

        self.path = path
        self.fps = fps
        self.frames = 0
        self._writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=quality)

    def append(self, frame) -> None:
        self._writer.append_data(as_uint8(frame))
        self.frames += 1

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
