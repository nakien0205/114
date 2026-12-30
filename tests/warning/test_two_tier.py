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
    assert a.two_tier and a.danger_high == vd.DANGER['high']
    default = vd.parse(['--source', 'x.mp4'])
    assert default.two_tier and vd.danger_policy(default)['location_ratio'] == 0.35
    for flags in (['--no-two-tier'], ['--hold'], ['--gate', 'fixed'], ['--gate-off']):
        old = vd.parse(['--source', 'x.mp4', *flags])
        assert not old.two_tier and not old.danger_location
    assert not vd.parse(['--source', 'x.mp4', '--two-tier', '--gate-off']).danger_location
    with pytest.raises(SystemExit):
        vd.parse(['--source', 'x.mp4', '--no-two-tier', '--danger-location'])


def _danger(*flags):
    return vd.AlarmLogic(**vd.danger_policy(vd.parse(['--source', 'x.mp4', *flags])))


def _box(x, size=1, score=0.6):
    # 12 by 16, diagonal 20. L35 allows a 7 pixel shift.
    return [x - 6 * size, 16 - 8 * size, x + 6 * size, 16 + 8 * size, score, 0]


def test_location_requires_one_current_anchor_and_resets():
    alarm, old = _danger(), _danger('--no-danger-location')
    for i, x in enumerate([20, 25, 30, 35]):
        assert alarm.step(i / 4, [_box(x)])[0] is None
        event, _ = old.step(i / 4, [_box(x)])
    assert event == 'start'
    alarm.reset()
    assert alarm.step(1, [_box(30)])[0] is None
    for i in (5, 6):
        alarm.step(i / 4, [_box(30)])
    assert alarm.step(1.75, [_box(100), _box(37)])[0] == 'start'
    assert alarm.step(3, [_box(150, score=0.3)])[0] is None
    assert alarm.active and alarm.step(4.51, [])[0] == 'end'


@pytest.mark.parametrize('x, expected', [(44, 'start'), (44.01, None)])
def test_location_uses_larger_diagonal_and_only_high_hits(x, expected):
    alarm = _danger()
    for i in range(3):
        alarm.step(i / 4, [_box(30, size=2), _box(x, score=0.59)])
    assert alarm.step(0.75, [_box(x)])[0] == expected


def test_parse_gate_sets_the_tested_danger_wait():
    p = lambda *x: vd.parse(['--source', 'x.mp4', '--two-tier', *x])
    assert (p().gate, p().danger_confirm) == ('flicker1', 1.0)
    assert (p('--gate', 'fixed').gate, p('--gate', 'fixed').danger_confirm) == ('fixed', 0.5)
    assert (p('--gate-off').gate, p('--gate-off').danger_confirm) == ('off', 0.5)
    assert p('--danger-confirm', '2').danger_confirm == 2.0
