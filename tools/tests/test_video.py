"""Replay videos stream frame by frame and play in real time (myoassist_utils/video.py).

The CO replays used to be encoded at a fixed 100 fps from a 50 Hz rollout, so they played at twice
the speed, and they held every frame in memory until the end of the rollout.
"""

from __future__ import annotations

import numpy as np
import pytest

from myoassist_utils.video import VideoWriter, as_uint8, frame_stride, realtime_fps

imageio = pytest.importorskip("imageio")


def test_realtime_fps_is_one_frame_per_step():
    assert realtime_fps(0.02) == pytest.approx(50.0)  # the CO reflex rollout
    with pytest.raises(ValueError):
        realtime_fps(0.0)


def test_frame_stride_keeps_real_time():
    assert frame_stride(50.0) == (1, 50.0)  # default: every control step
    assert frame_stride(50.0, 25) == (2, 25.0)  # every second step, half the renders
    assert frame_stride(50.0, 30) == (2, 25.0)  # nearest whole stride; the rate follows it
    assert frame_stride(50.0, 100) == (1, 50.0)  # no faster than the steps
    with pytest.raises(ValueError):
        frame_stride(50.0, 0)


def test_as_uint8_scales_unit_floats():
    np.testing.assert_array_equal(as_uint8(np.full((2, 2, 3), 1.0)), np.full((2, 2, 3), 255, np.uint8))
    frame = np.full((2, 2, 3), 7, np.uint8)
    assert as_uint8(frame) is frame


def test_writer_streams_frames_at_the_given_rate(tmp_path):
    path = str(tmp_path / "replay.mp4")
    rng = np.random.default_rng(0)
    with VideoWriter(path, realtime_fps(0.02)) as writer:
        for _ in range(25):
            writer.append(rng.integers(0, 255, (64, 96, 3), dtype=np.uint8))
    assert writer.frames == 25
    reader = imageio.get_reader(path)
    meta = reader.get_meta_data()
    n = sum(1 for _ in reader)
    reader.close()
    assert meta["fps"] == pytest.approx(50.0)
    assert n == 25
    assert meta["duration"] == pytest.approx(0.5, abs=0.05)  # 25 steps of 20 ms: real time
