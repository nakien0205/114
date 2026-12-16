"""Hold rule for good fire (owner, 10 Dec 2026): a small, steady fire is detected but does not raise an alarm.

Since 10 Dec `flame` is merged into `fire`, so candles, lighters and stove flames are `fire` boxes. The model cannot
tell a candle from the first flame of a real fire, so this rule decides on behaviour instead of class:

- `AlarmLogic` (vms_demo.py, unchanged) still finds fire episodes (score, confirm, grace).
- While an episode is open it is *held*: reported as "fire seen, monitoring", with no alarm.
- It is *released* as an alarm as soon as one fire track is big or growing:
    - size:   every size of the track in the last `hold` s is >= `size_px`, and the track is at least `hold` s old;
    - growth: median size over the last `med` s >= `factor` x median size over [t - window, t - window + med],
              the track is at least `window` s old, and the condition has held for `persist` s.
  Size = sqrt(box area) in model-input pixels (native box x 640 / long side), so it does not depend on resolution.
- Tracks link fire boxes >= `conf` frame to frame by IoU >= `link` (greedy, highest score first) and survive misses
  up to `gap` s. A track runs before, during and after episodes, so a candle that later grows is still caught, and a
  trigger stays on for the rest of the track's life.

Smoke (owner, 10 Dec), for a checkpoint with a `smoke` class:
- smoke alone is a *warning*, never an alarm (`SmokeWarning`: the same `AlarmLogic` on the smoke class);
- smoke plus fire is an alarm: a held fire episode is also released when a confirmed smoke box (a smoke warning is
  open) lies on or near a shown fire box, i.e. touches the fire box grown by `smoke_near` x its width and height on
  every side.

The tracker and the two triggers are those of GrowthRuleV2 in
research/real-life-fix-20261201/eval/harness.py (tracker 'box', size_mode 'plain'), made online. The rule can only
delay or remove alarms, never add one. With `HoldParams(enabled=False)` the demo uses plain `AlarmLogic`.
Defaults are placeholders from the 1 Dec proxy study (GROWTH_RULE_JITTER.md); choose them again on development data
with the final model (research/candle-hold-20261210/).
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, asdict


@dataclass
class HoldParams:
    enabled: bool = True
    size_px: float = 96.0
    factor: float = 1.3
    window: float = 5.0
    med: float = 0.5
    persist: float = 1.0
    hold: float = 0.5
    gap: float = 20.0
    link: float = 0.1
    smoke_release: bool = True
    smoke_near: float = 1.0

    def as_dict(self):
        return asdict(self)


def _med(v):
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


class TrackTrigger:
    """Online fire tracker; `update` returns the tracks that are triggered (big or growing) at time t."""

    def __init__(self, p: HoldParams, conf: float, scale: float):
        self.p, self.conf, self.scale = p, conf, scale
        self.reset()

    def reset(self):
        self.live, self.nid = [], 0

    def _trigger(self, tr, t):
        p, ts, ss = self.p, tr['ts'], tr['ss']
        i = len(ts) - 1
        last_med = _med(ss[bisect.bisect_left(ts, t - p.med):])
        if t - tr['first'] >= p.hold and min(ss[bisect.bisect_left(ts, t - p.hold):]) >= p.size_px:
            return 'size'
        early = None
        if t - tr['first'] >= p.window:
            first = ss[bisect.bisect_left(ts, t - p.window):bisect.bisect_right(ts, t - p.window + p.med)]
            if first:
                early = _med(first)
        if early is not None and last_med >= p.factor * early:
            tr['since'] = t if tr['since'] is None else tr['since']
            if t - tr['since'] >= p.persist:
                return 'growth'
        else:
            tr['since'] = None
        return None

    def update(self, t, boxes):
        """boxes: [x1, y1, x2, y2, score, ...] of the fire class only."""
        p = self.p
        self.live = [tr for tr in self.live if t - tr['last'] <= p.gap]
        used = set()
        for b in sorted((b for b in boxes if b[4] >= self.conf), key=lambda b: -b[4]):
            best, bi = None, p.link
            for tr in self.live:
                if id(tr) in used:
                    continue
                v = _iou(b, tr['box'])
                if v >= bi:
                    best, bi = tr, v
            if best is None:
                best = dict(id=self.nid, first=t, ts=[], ss=[], since=None, why=None); self.nid += 1; self.live.append(best)
            used.add(id(best))
            best['box'], best['last'] = b, t
            best['ts'].append(t); best['ss'].append(((b[2] - b[0]) * (b[3] - b[1])) ** 0.5 * self.scale)
            keep = bisect.bisect_left(best['ts'], t - p.window - p.med - p.persist - 1.0)
            if keep:
                del best['ts'][:keep], best['ss'][:keep]
        fired = []
        for tr in self.live:  # a trigger latches for the life of the track (as GrowthRule)
            if id(tr) not in used:
                continue
            if tr['why'] is None:
                tr['why'] = self._trigger(tr, t)
            if tr['why']:
                fired.append(tr)
        return fired


def smoke_near_fire(fire, smoke, k):
    """True if any smoke box touches any fire box grown by k x its width and height on every side."""
    for f in fire:
        w, h = f[2] - f[0], f[3] - f[1]
        g = (f[0] - k * w, f[1] - k * h, f[2] + k * w, f[3] + k * h)
        if any(s[0] <= g[2] and g[0] <= s[2] and s[1] <= g[3] and g[1] <= s[3] for s in smoke):
            return True
    return False


class SmokeWarning:
    """Smoke-only warning: `AlarmLogic` on the smoke class. `step` returns ('warning_start' / 'warning_end' / None,
    the confirmed smoke boxes >= low while a warning is open)."""

    def __init__(self, logic, cls_id=1):
        self.logic, self.cid = logic, cls_id

    def reset(self):
        self.logic.reset()

    @property
    def active(self):
        return self.logic.active

    def step(self, t, dets):
        ev, shown = self.logic.step(t, [b[:5] + [0 if b[5] == self.cid else -1] for b in dets])
        return {'start': 'warning_start', 'end': 'warning_end'}.get(ev), (shown if self.logic.active else [])


class HeldAlarm:
    """Drop-in for AlarmLogic: same `step(t, dets) -> (event, shown)`, `active`, `start`, `last_seen`, `reset()`.

    `event` is 'start' / 'end' for real alarms only. `held_event` is 'held_start' / 'held_end' for fire episodes that
    are seen but not (yet) alarmed, and 'released' on the frame a held episode becomes an alarm. `why` says which
    trigger released it. `shown` holds the fire boxes >= low while an episode is open, alarmed or held.
    """

    def __init__(self, logic, params: HoldParams, scale: float):
        self.logic, self.p = logic, params
        self.trk = TrackTrigger(params, logic.p['low'], scale)
        self.reset()

    def reset(self):
        self.logic.reset(); self.trk.reset()
        self.released, self.why, self.start, self.held_event, self.held_start = False, None, None, None, None

    @property
    def active(self):
        return self.logic.active and self.released

    @property
    def held(self):
        return self.logic.active and not self.released

    @property
    def last_seen(self):
        return self.logic.last_seen

    def step(self, t, dets, smoke=()):
        """smoke: confirmed smoke boxes from SmokeWarning (empty without a smoke class)."""
        self.held_event = None
        inner, shown = self.logic.step(t, dets)
        fired = self.trk.update(t, [b for b in dets if b[5] == 0])
        event = None
        if inner == 'start':
            self.released, self.why, self.start, self.held_start = False, None, None, t
            self.held_event = 'held_start'
        why = fired[0]['why'] if fired else None
        if why is None and smoke and self.p.smoke_release and shown and smoke_near_fire(shown, smoke, self.p.smoke_near):
            why = 'smoke'
        if self.logic.active and not self.released and shown and why:
            self.released, self.why, self.start = True, why, t
            event = 'start'
            self.held_event = None if inner == 'start' else 'released'
        if inner == 'end':
            if self.released:
                event = 'end'
            else:
                self.held_event = 'held_end'
            self.released = False
        return event, shown
