"""Live demo: the flicker map sees every camera frame even when the detector is slow, and alarm time follows the camera."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from fire_warning import vms_demo as vd  # noqa: E402


class Source:
    """Stands in for Reader._open(): numbered frames; live ones arrive at `fps`, then `gap` or silence."""
    def __init__(self, frames, fps, live):
        self.frames, self.fps, self.live, self.k = frames, fps, live, 0

    def get(self, prop):
        return self.fps if prop == vd.cv2.CAP_PROP_FPS else 1000 * (self.k - 1) / self.fps

    def read(self):
        if self.k >= len(self.frames):
            if self.live:
                time.sleep(3600)
            return False, None
        if self.live:
            time.sleep(1 / self.fps)
        self.k += 1
        return True, self.frames[self.k - 1]

    def release(self):
        pass


def make_frames(n, seed=0):
    return list(np.random.default_rng(seed).integers(0, 255, (n, 48, 64, 3), np.uint8))


def reference_maps(frames, fps):
    f = vd.FlickerMap(fps)
    return [f.update(x).copy() for x in frames]


def reader(monkeypatch, frames, fps, live):
    monkeypatch.setattr(vd.Reader, '_open', lambda self: Source(frames, fps, live))
    return vd.Reader('x', live, False)


def test_slow_detector_keeps_full_rate_map(monkeypatch):
    frames, fps = make_frames(60), 100
    ref = reference_maps(frames, fps)
    r = reader(monkeypatch, frames, fps, True); p = vd.Prep(r, fps); seen = []
    while not seen or seen[-1] < 59:
        kind, n, frame, _, (_, fm, _) = p.get()
        assert kind == 'frame' and np.array_equal(frame, frames[n])
        assert np.array_equal(fm[0, 0].numpy(), vd.letterbox_map(ref[n], *frame.shape[:2]))
        seen.append(n); time.sleep(0.05)
    assert seen == sorted(set(seen)) and r.dropped == 0
    assert p.skipped > 20 and len(seen) + p.skipped == 60


def test_file_skips_nothing(monkeypatch):
    frames = make_frames(30); ref = reference_maps(frames, 100)
    p = vd.Prep(reader(monkeypatch, frames, 100, False), 100); seen = []
    while True:
        kind, n, frame, _, prepped = p.get()
        if kind == 'eof':
            break
        assert np.array_equal(prepped[1][0, 0].numpy(), vd.letterbox_map(ref[n], *frame.shape[:2]))
        seen.append(n); time.sleep(0.005)
    assert seen == list(range(30)) and p.skipped == 0


def test_gap_discards_waiting_frames():
    class Feed:
        live, items = True, [('frame', k, f, 0.0) for k, f in enumerate(make_frames(3))] + [('gap', 3, None, None), ('frame', 3, make_frames(1)[0], 0.0)]

        def get(self):
            if not self.items:
                time.sleep(3600)
            return self.items.pop(0)
    p = vd.Prep(Feed(), 25); time.sleep(0.5)
    assert [p.get()[:2] for _ in range(2)] == [('gap', 3), ('frame', 3)] and p.skipped == 3
    assert len(p.flick.ring) == 1  # history restarted after the gap


@pytest.mark.parametrize('delay', [0.0, 0.08])
@pytest.mark.parametrize('two_tier', [False, True])
def test_alarm_time_follows_camera_frames(monkeypatch, tmp_path, delay, two_tier):
    """Fire on every frame. Measure alarm start in camera time for both policies."""
    class Det:
        sha, device, half, graph = 'x', argparse.Namespace(type='cpu'), False, None

        def __init__(self, *a, **k):
            pass

        def infer(self, x, fm):
            time.sleep(delay); return [None]

        def to_native(self, d, geo):
            return [[1, 1, 9, 9, 0.9, 0]]
    monkeypatch.setattr(vd, 'GatedDetector', Det)
    monkeypatch.setattr(vd.Reader, '_open', lambda self: Source(make_frames(120), 50, True))
    flags = ['--no-screen-filter'] if two_tier else ['--no-two-tier']
    s = vd.run(vd.parse(['--source', 'fake://cam', '--fps', '50', '--out', str(tmp_path),
                         '--max-frames', '15' if delay else '60', '--device', 'cpu', '--silent', *flags]))
    ev = [json.loads(x) for x in (tmp_path / 'events.jsonl').read_text().splitlines()]
    start = next(e for e in ev if e['kind'] == 'alarm_start')
    assert start['t'] == pytest.approx(start['frame'] / 50, abs=0.001)
    if two_tier:
        assert s['danger_policy']['location_ratio'] == 0.35
        assert next(e['t'] for e in ev if e['kind'] == 'suspect_start') < start['t']
        assert 0.75 <= start['t'] <= 1.1
    else:
        assert 0.2 <= start['t'] <= 0.7
    assert (s['frames_skipped_by_detector'] > 20) if delay else (s['frames_skipped_by_detector'] == 0)
