"""Two-tier danger in the VMS demo (TWOTIER_V3.md): screen filter rules and the danger tier's alarm timing."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
vd = pytest.importorskip('fire_warning.vms_demo')


class StubFilter(vd.ScreenFilter):
    """ScreenFilter with a fixed screen box instead of the COCO model."""
    def __init__(self, boxes):
        self.screen, self.device, self.half = boxes, 'cpu', False
        self.reset()

    def detect(self, frame):
        return list(self.screen)


def test_screen_filter_drops_only_fire_centred_in_a_screen():
    f = StubFilter([[100, 100, 300, 300]])
    inside, outside = [150, 150, 250, 250, 0.9, 0], [400, 400, 450, 450, 0.9, 0]
    smoke_inside = [150, 150, 250, 250, 0.9, 1]
    assert f(0.0, None, [inside, outside, smoke_inside]) == [outside, smoke_inside]
    assert f.checks == 1


def test_screen_filter_checks_at_most_every_step_and_only_when_hot():
    f = StubFilter([[0, 0, 10, 10]])
    cold = [[400, 400, 450, 450, 0.10, 0]]          # below LOW: no check
    hot = [[400, 400, 450, 450, 0.50, 0]]
    f(0.0, None, cold)
    assert f.checks == 0
    for t in (0.0, 0.1, 0.2, 0.49):
        f(t, None, hot)
    assert f.checks == 1
    f(0.5, None, hot)
    assert f.checks == 2


def test_danger_tier_needs_the_longer_confirm():
    suspect = vd.AlarmLogic(**vd.POLICY[True])
    danger = vd.AlarmLogic(**dict(vd.POLICY[True], confirm=2.0, high=0.40))
    box = [10, 10, 50, 50, 0.6, 0]
    starts = {'suspect': None, 'danger': None}
    for i in range(int(3.0 * 25)):
        t = i / 25
        if suspect.step(t, [box])[0] == 'start' and starts['suspect'] is None:
            starts['suspect'] = t
        if danger.step(t, [box])[0] == 'start' and starts['danger'] is None:
            starts['danger'] = t
    assert starts['suspect'] == pytest.approx(0.28, abs=0.02)  # 0.25 s bins: confirm c needs bins 0..c/0.25-1
    assert starts['danger'] == pytest.approx(1.76, abs=0.02)


def test_parse_two_tier_flags():
    a = vd.parse(['--source', 'x.mp4', '--two-tier'])
    assert a.two_tier and a.danger_confirm == vd.DANGER['confirm'] and a.danger_high == vd.DANGER['high']
    assert not vd.parse(['--source', 'x.mp4']).two_tier
