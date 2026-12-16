"""Live fire warning for a VMS: plain YOLO26n-P2 + training-free flicker gate on a camera stream (30 Nov 2026).

Per frame, exactly as research/flicker-check-20261126/cache_video_gate.py (the evaluated development replay):
  - causal flicker map: grey, long side 640 (INTER_AREA), lag round(fps/25) difference, minus the frame median,
    clipped at 0, exponential average with a 0.5 s time constant; letterboxed like the image (zeros in the padding);
  - image letterboxed to 640 (INTER_LINEAR, pad 114), RGB, FP32;
  - fire logits shifted by the gate (a = 1, T = T90 = 14.424) before the end-to-end top-k; confidence floor 0.05.
Alarm logic: research/home-videos-split-20261117/video-stage/replay.py `episodes()`, run online (fire class only).
Policy from research/flicker-check-20261126/FROZEN_TEST.md: gate on 0.40 / 0.30 / 0.5 s / 1.5 s,
gate off 0.30 / 0.20 / 0.5 s / 1.5 s.

Outputs: alarm events to a VMS (HTTP URL and/or Milestone-style TCP generic event), snapshot + JSON per episode,
an annotated RTSP stream (via ffmpeg into an RTSP server such as MediaMTX), an optional window, and a run summary.
This is a demonstration tool. It does not change any threshold and produces no test evidence.

Two tiers (--two-tier, research/finetune-20261214/TWOTIER_V3.md, 14 Dec 2026): the policy above becomes the
"suspect" tier (boxes shown, amber banner, no alarm sinks). The fire alarm ("danger") comes from a stricter AlarmLogic
(--danger-confirm, --danger-high) fed with the fire boxes left after a screen filter (stock COCO detector: a fire box
whose centre lies inside a TV / laptop / phone box is dropped). The screen filter is a pipeline rule, not the model.

Example:
  python scripts/vms_demo.py --source rtsp://127.0.0.1:8554/cam1 --fps 30 \
      --publish rtsp://127.0.0.1:8554/cam1_ai --alarm-url "http://127.0.0.1:8090/command/..." --out output/vms_demo
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import queue
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch

from .alarm_hold import HeldAlarm, HoldParams, SmokeWarning
from .flicker_gate import attach

IMG, LONG, TAU_S, TARGET_HZ, FLOOR = 640, 640, 0.5, 25.0, 0.05
T90 = 14.424218750000001  # research/flicker-check-20261126/flicker_checks.json thresholds.T90
POLICY = {True: dict(high=0.40, low=0.30, confirm=0.5, grace=1.5),   # gate on (FROZEN_TEST.md)
          False: dict(high=0.30, low=0.20, confirm=0.5, grace=1.5)}  # gate off
DANGER = dict(confirm=0.5, high=0.60)  # two-tier danger: TWOTIER_V3.md stage 2 choice (research/twotier-v3-20261214/RESULTS_VIDEO.md)
_REPO = Path(__file__).resolve().parents[2]
WEIGHTS = _REPO / 'models/mneg' if (_REPO / 'models/mneg').is_dir() else Path.home() / 'Downloads/Fire/weights'
CHECKPOINTS = {'42': (WEIGHTS / 'mneg_42_last.pt', 'baf45bb0444f38b9cebaf81eb65e4609ea6217c4769bbf02e1c48d7c11dfffba'),
               '2026': (WEIGHTS / 'mneg_2026_last.pt', 'd1e3c76b1a23670f6ba8b51416954ca3bd87450f6f9a272ca8bb684e52b4c8a5')}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ preprocessing (copied from the research code)
def letterbox(img):
    """research/glance-zoom-screen-20261125/screen_eval.py letterbox()."""
    h, w = img.shape[:2]
    r = IMG / max(h, w)
    nh, nw = round(h * r), round(w * r)
    out = np.full((IMG, IMG, 3), 114, np.uint8)
    top, left = (IMG - nh) // 2, (IMG - nw) // 2
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, left, top


def to_tensor(arr):
    """research/glance-zoom-screen-20261125/screen_eval.py to_tensor()."""
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).float().div(255)


def letterbox_map(m, H, W):
    """research/flicker-check-20261126/eval_gate.py letterbox_map()."""
    r = IMG / max(H, W)
    nh, nw = round(H * r), round(W * r)
    assert m.shape == (nh, nw), (m.shape, nh, nw)
    out = np.zeros((IMG, IMG), np.float32)
    top, left = (IMG - nh) // 2, (IMG - nw) // 2
    out[top:top + nh, left:left + nw] = m
    return out


class FlickerMap:
    """Causal flicker map, as in cache_video_gate.py / flicker_maps.py."""
    def __init__(self, fps):
        self.L, self.a = max(1, round(fps / TARGET_HZ)), 1.0 / (TAU_S * fps)
        self.reset()

    def reset(self):
        self.ring, self.F = [], None

    def update(self, frame):
        H, W = frame.shape[:2]
        s = LONG / max(H, W)
        g = cv2.cvtColor(cv2.resize(frame, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.ring.append(g)
        if len(self.ring) > self.L + 1:
            self.ring.pop(0)
        if len(self.ring) == self.L + 1:
            d = np.abs(g - self.ring[0]); d = np.clip(d - float(np.median(d)), 0, None)
            self.F = d if self.F is None else (1 - self.a) * self.F + self.a * d
        return self.F if self.F is not None else np.zeros_like(g)


# ------------------------------------------------------------------ detector
def prepare(frame_bgr, fmap):
    """CPU part of one frame: letterboxed image tensor, letterboxed flicker map, geometry."""
    H, W = frame_bgr.shape[:2]
    lb, r, left, top = letterbox(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    return to_tensor(lb)[None], torch.from_numpy(letterbox_map(fmap, H, W))[None, None], (r, left, top, W, H)


class GatedDetector:
    """Plain YOLO26n-P2 with the flicker gate in its Detect head.

    cuda_graph: the network up to the end-to-end top-k is captured once as a CUDA graph (static batch-1 shapes) and
    replayed per frame; the top-k step (Detect.postprocess) runs normally afterwards. Same kernels, same order:
    outputs are bit-identical to the eager forward (checked in research/vms-demo-20261130/RESULTS.md); it only removes
    Python and kernel-launch overhead."""
    def __init__(self, seed='42', gate=True, device='cuda', half=False, cuda_graph=True):
        path, sha = CHECKPOINTS[seed]
        got = sha_file(path)
        if got != sha:
            raise RuntimeError(f'Checkpoint hash mismatch for seed {seed}: {got}')
        from ultralytics.nn.tasks import load_checkpoint
        self.device = torch.device(device if device != 'cuda' or torch.cuda.is_available() else 'cpu')
        m, _ = load_checkpoint(str(path), device='cpu', inplace=False, fuse=False)
        assert m.names == {0: 'fire', 1: 'smoke'}
        self.model = m.to(self.device).float().eval()
        self.head = attach(self.model, a=1.0 if gate else 0.0, T=T90)
        self.half = half and self.device.type == 'cuda'
        self.dt = torch.float16 if self.half else torch.float32
        if self.half:
            self.model.half()
        self.gate, self.seed, self.sha, self.path = gate, seed, sha, str(path)
        self.graph = None
        if cuda_graph and self.device.type == 'cuda':
            self._capture()

    @torch.no_grad()
    def _capture(self):
        self.x_static = torch.zeros(1, 3, IMG, IMG, device=self.device, dtype=self.dt)
        self.f_static = torch.zeros(1, 1, IMG, IMG, device=self.device, dtype=self.dt)
        self.post = self.head.postprocess
        self.head.flicker = self.f_static
        self.head.postprocess = lambda p: p  # capture everything before the top-k
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self.model(self.x_static)
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.raw_static = self.model(self.x_static)[0]
        self.head.postprocess = self.post

    @torch.no_grad()
    def infer(self, x, fm):
        """x, fm: CPU tensors from prepare(). Returns B x 300 x 6 predictions on the CPU (letterboxed pixels)."""
        if self.graph is not None:
            self.x_static.copy_(x.to(self.device, self.dt, non_blocking=True))
            self.f_static.copy_(fm.to(self.device, self.dt, non_blocking=True))
            self.graph.replay()
            return self.post(self.raw_static).float().cpu()
        self.head.flicker = fm.to(self.device, self.dt)
        pred = self.model(x.to(self.device, self.dt))[0].float().cpu()
        self.head.flicker = None
        return pred

    def __call__(self, frame_bgr, fmap):
        """Return detections in native pixels: list of [x1, y1, x2, y2, conf, cls] with conf >= FLOOR."""
        x, fm, geo = prepare(frame_bgr, fmap)
        return self.to_native(self.infer(x, fm)[0], geo)

    @staticmethod
    def to_native(pred, geo):
        r, left, top, W, H = geo
        d = pred[pred[:, 4] >= FLOOR]
        x1 = ((d[:, 0] - left) / r).clamp(0, W); x2 = ((d[:, 2] - left) / r).clamp(0, W)
        y1 = ((d[:, 1] - top) / r).clamp(0, H); y2 = ((d[:, 3] - top) / r).clamp(0, H)
        return [[float(a), float(b), float(c), float(e), float(cf), int(k)]
                for a, b, c, e, cf, k in zip(x1, y1, x2, y2, d[:, 4], d[:, 5])]


# ------------------------------------------------------------------ alarm logic (replay.py episodes(), online)
class AlarmLogic:
    def __init__(self, high, low, confirm, grace):
        self.p = dict(high=high, low=low, confirm=confirm, grace=grace)
        self.reset()

    def reset(self):
        self.active, self.last_seen, self.start, self.hit_bins = False, None, None, []

    def step(self, t, dets):
        """Return (event, shown): event is 'start', 'end' or None; shown are fire boxes >= low while active.
        An 'end' event refers to the episode that ended at self.last_seen (as replay.py records it)."""
        p, event = self.p, None
        fire = [b for b in dets if b[5] == 0]
        fresh = any(b[4] >= p['high'] for b in fire); seen = [b for b in fire if b[4] >= p['low']]
        if fresh:
            self.hit_bins.append(t)
        self.hit_bins = [x for x in self.hit_bins if t - x <= p['confirm']]  # older hits can never count again
        if not self.active and fresh:
            if p['confirm'] == 0:
                ok = True
            else:
                bins = {int((t - x) / 0.25) for x in self.hit_bins if 0 <= t - x <= p['confirm']}
                ok = all(k in bins for k in range(int(p['confirm'] / 0.25)))
            if ok:
                self.active, self.start, self.last_seen, event = True, t, t, 'start'
        shown = []
        if self.active:
            if seen:
                self.last_seen, shown = t, seen
            elif t - self.last_seen > p['grace']:
                self.active, event = False, 'end'
        return event, shown


# ------------------------------------------------------------------ screen filter (two-tier danger only)
SCREEN_WEIGHTS = Path(__file__).resolve().parents[2] / 'research/home-fire-challenger-20261023/verification-assets/yolo26m.pt'
if not SCREEN_WEIGHTS.exists():
    SCREEN_WEIGHTS = Path('yolo26m.pt')  # stock COCO weights; Ultralytics downloads them on first use


class ScreenFilter:
    """research/alarm-strict-20261214/screen_cache.py, run online: a stock COCO detector (tv 62, laptop 63, cell phone
    67; conf 0.25; 640 px) runs on a frame only when it has a fire box >= low, at most once per step seconds. Each frame
    uses the latest screen result at or before it; fire boxes whose centre lies inside a screen box are dropped. It can
    only remove fire boxes, never add one."""
    CLASSES, CONF, LOW, STEP = [62, 63, 67], 0.25, 0.20, 0.5

    def __init__(self, weights, device):
        from ultralytics import YOLO
        self.model, self.device = YOLO(str(weights)), device
        self.half = str(device).startswith('cuda')
        self.reset()

    def reset(self):
        self.last_t, self.boxes, self.checks = -1e9, [], 0

    def detect(self, frame):
        r = self.model.predict(frame, conf=self.CONF, imgsz=640, half=self.half, device=self.device, verbose=False,
                               classes=self.CLASSES)[0]
        return [[float(v) for v in b] for b in r.boxes.xyxy.cpu().numpy()]

    def __call__(self, t, frame, dets, fire_cls=0):
        if any(b[5] == fire_cls and b[4] >= self.LOW for b in dets) and t - self.last_t >= self.STEP:
            self.boxes, self.last_t = self.detect(frame), t
            self.checks += 1
        if not self.boxes:
            return dets
        return [b for b in dets if b[5] != fire_cls or not any(
            s[0] <= (b[0] + b[2]) / 2 <= s[2] and s[1] <= (b[1] + b[3]) / 2 <= s[3] for s in self.boxes)]


# ------------------------------------------------------------------ outputs
class AlarmSinks:
    """Sends events without blocking the detector; failures are logged, never raised."""
    def __init__(self, args, out_dir, log):
        self.args, self.out, self.log = args, Path(out_dir), log
        self.q = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()

    def emit(self, kind, info):
        self.q.put((kind, info))

    def _worker(self):
        while True:
            kind, info = self.q.get()
            a = self.args
            if kind == 'start':
                if a.alarm_url:
                    self._http(a.alarm_url, info)
                if a.milestone:
                    self._tcp(a.milestone, a.event_text)
                if not a.silent and sys.platform == 'win32':
                    import winsound
                    for _ in range(3):
                        winsound.Beep(1100, 200)
            elif kind == 'warning':
                if a.warning_url:
                    self._http(a.warning_url, info)
            elif kind == 'suspect':
                if getattr(a, 'suspect_url', None):
                    self._http(a.suspect_url, info)
            elif kind == 'end':
                if a.alarm_end_url:
                    self._http(a.alarm_end_url, info)
                if a.milestone and a.end_event_text:
                    self._tcp(a.milestone, a.end_event_text)

    def _http(self, url, info):
        t0 = time.time()
        try:
            if self.args.alarm_post:
                req = urllib.request.Request(url, data=json.dumps(info).encode(), headers={'Content-Type': 'application/json'})
            else:
                req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=5) as r:
                body = r.read(300).decode(errors='replace')
            self.log(dict(sink='http', url=url, status=r.status, ms=round(1000 * (time.time() - t0), 1), body=body))
        except Exception as e:
            self.log(dict(sink='http', url=url, error=repr(e)))

    def _tcp(self, hostport, text):
        host, port = hostport.rsplit(':', 1)
        try:
            with socket.create_connection((host, int(port)), timeout=5) as s:  # one connection per event
                s.sendall(text.encode('ascii'))
            self.log(dict(sink='tcp', to=hostport, text=text, ok=True))
        except Exception as e:
            self.log(dict(sink='tcp', to=hostport, text=text, error=repr(e)))


class Publisher:
    """Annotated frames -> ffmpeg -> RTSP server. Drops display frames if ffmpeg falls behind (detection unaffected)."""
    def __init__(self, url, width, height, fps, ffmpeg):
        self.dropped = 0
        self.proc = subprocess.Popen(
            [ffmpeg, '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{width}x{height}',
             '-r', f'{fps:.3f}', '-i', '-', '-c:v', 'libx264', '-preset', 'ultrafast', '-tune', 'zerolatency',
             '-pix_fmt', 'yuv420p', '-g', str(max(1, round(fps))), '-f', 'rtsp', '-rtsp_transport', 'tcp', url],
            stdin=subprocess.PIPE)
        self.q = queue.Queue(maxsize=8)
        threading.Thread(target=self._worker, daemon=True).start()

    def put(self, frame):
        try:
            self.q.put_nowait(frame)
        except queue.Full:
            self.dropped += 1

    def _worker(self):
        while True:
            f = self.q.get()
            if f is None:
                break
            try:
                self.proc.stdin.write(f.tobytes())
            except (BrokenPipeError, OSError):
                break

    def close(self):
        self.q.put(None)
        time.sleep(0.2)
        try:
            self.proc.stdin.close(); self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def draw(frame, shown, active, gate, fps, dropped, title, suspect=False):
    """active: the fire alarm (danger) is on. suspect: two-tier suspect episode on, no alarm (amber)."""
    img = frame.copy()
    col = (0, 0, 255) if active or not suspect else (0, 170, 255)
    for x1, y1, x2, y2, cf, _ in shown:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), col, 3)
        cv2.putText(img, f'fire {cf:.2f}', (int(x1), max(18, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    h, w = img.shape[:2]
    if active:
        cv2.rectangle(img, (0, 0), (w, 44), (0, 0, 200), -1)
        cv2.putText(img, 'FIRE ALARM', (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    elif suspect:
        cv2.rectangle(img, (0, 0), (w, 44), (0, 140, 230), -1)
        cv2.putText(img, 'SUSPECTED FIRE - CHECKING', (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    info = f'{title} | gate {"ON" if gate else "OFF"} | {fps:.1f} fps | dropped {dropped}'
    fs = 0.6
    while fs > 0.3 and cv2.getTextSize(info, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0][0] > w - 24:
        fs -= 0.05
    cv2.putText(img, info, (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 4)
    cv2.putText(img, info, (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1)
    return img


# ------------------------------------------------------------------ source
class Reader:
    """Reads frames in a thread. Live sources: bounded queue, frames that do not fit are dropped and counted
    (the flicker map then sees a gap). Files: every frame is delivered (optionally paced to real time)."""
    def __init__(self, source, live, realtime, queue_size=64):
        self.source, self.live, self.realtime = source, live, realtime
        self.cap = self._open()
        self.fps_reported = self.cap.get(cv2.CAP_PROP_FPS)
        self.q = queue.Queue(maxsize=queue_size if live else 256)
        self.dropped, self.reconnects, self.stopped = 0, 0, False
        threading.Thread(target=self._worker, daemon=True).start()

    def _open(self):
        src = int(self.source) if str(self.source).isdecimal() else self.source
        cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG) if isinstance(src, str) else cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f'Cannot open source {self.source}')
        return cap

    def _worker(self):
        t0, n = time.time(), 0
        while not self.stopped:
            ok, frame = self.cap.read()
            if not ok:
                if self.live:
                    self.q.put(('gap', None, None)); self.cap.release()
                    while not self.stopped:
                        time.sleep(1.0)
                        try:
                            self.cap = self._open(); self.reconnects += 1; break
                        except RuntimeError:
                            pass
                    continue
                self.q.put(('eof', None, None)); return
            pos = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if self.live:
                try:
                    self.q.put_nowait(('frame', frame, pos))
                except queue.Full:
                    self.dropped += 1
            else:
                if self.realtime and self.fps_reported > 0:
                    wait = t0 + n / self.fps_reported - time.time()
                    if wait > 0:
                        time.sleep(wait)
                self.q.put(('frame', frame, pos)); n += 1

    def get(self):
        return self.q.get()

    def stop(self):
        self.stopped = True


# ------------------------------------------------------------------ main loop
class View:
    """Drawing, RTSP publishing, MP4 recording and the local window, in their own thread (never blocks detection;
    if it falls behind, display frames are dropped and counted)."""
    def __init__(self, args, fps):
        self.args, self.fps, self.pub, self.writer, self.dropped, self.quit = args, fps, None, None, 0, False
        self.q = queue.Queue(maxsize=8)
        self.t = threading.Thread(target=self._worker, daemon=True); self.t.start()

    def put(self, item):
        try:
            self.q.put_nowait(item)
        except queue.Full:
            self.dropped += 1

    def _worker(self):
        a = self.args
        while True:
            item = self.q.get()
            if item is None:
                break
            frame, shown, active, gate, cur_fps, dropped, suspect = item
            view = draw(frame, shown, active, gate, cur_fps, dropped, a.title, suspect)
            if a.view_width and view.shape[1] > a.view_width:
                s = a.view_width / view.shape[1]
                view = cv2.resize(view, (a.view_width, round(view.shape[0] * s) // 2 * 2), interpolation=cv2.INTER_AREA)
            if view.shape[0] % 2 or view.shape[1] % 2:  # x264 / yuv420p needs even sizes
                view = view[:view.shape[0] // 2 * 2, :view.shape[1] // 2 * 2]
            if a.publish:
                if self.pub is None:
                    self.pub = Publisher(a.publish, view.shape[1], view.shape[0], self.fps, a.ffmpeg)
                self.pub.put(view)
            if a.record:
                if self.writer is None:
                    self.writer = cv2.VideoWriter(a.record, cv2.VideoWriter_fourcc(*'mp4v'), self.fps, (view.shape[1], view.shape[0]))
                self.writer.write(view)
            if a.show:
                cv2.imshow(a.title, view)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self.quit = True

    def close(self):
        self.q.put(None); self.t.join(timeout=10)
        if self.pub:
            self.pub.close()
        if self.writer:
            self.writer.release()
        if self.args.show:
            cv2.destroyAllWindows()


class Prep:
    """Flicker map + letterbox in their own thread, in frame order (the flicker map must see every frame in order)."""
    def __init__(self, reader, fps):
        self.reader, self.flick = reader, FlickerMap(fps)
        self.q = queue.Queue(maxsize=4)
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        while True:
            kind, frame, pos = self.reader.get()
            if kind == 'gap':
                self.flick.reset()
            if kind != 'frame':
                self.q.put((kind, None, None, None))
                if kind == 'eof':
                    return
                continue
            fmap = self.flick.update(frame)
            self.q.put(('frame', frame, pos, prepare(frame, fmap)))

    def get(self):
        return self.q.get()


def run(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    events_path = out / 'events.jsonl'

    def log(rec):
        rec = dict(wall=time.strftime('%Y-%m-%d %H:%M:%S'), **rec)
        print(json.dumps(rec), flush=True)
        with open(events_path, 'a', encoding='utf-8') as fh:
            fh.write(json.dumps(rec) + '\n')

    gate = not args.gate_off
    det = GatedDetector(args.seed, gate, args.device, args.half, cuda_graph=not args.no_cuda_graph)
    pol = POLICY[gate].copy()
    live = not Path(str(args.source)).is_file()
    reader = Reader(args.source, live, args.realtime)
    fps = args.fps or reader.fps_reported
    if not fps or fps <= 0 or fps > 240:
        raise RuntimeError(f'Unusable source fps {reader.fps_reported}; pass --fps')
    clock = args.clock or ('pts' if not live else 'frames')
    prep, logic = Prep(reader, fps), AlarmLogic(**pol)
    hold = HoldParams(enabled=True, size_px=args.hold_size, factor=args.hold_factor, window=args.hold_window,
                      persist=args.hold_persist, gap=args.hold_gap) if args.hold else None
    spol = dict(pol, high=args.smoke_high if args.smoke_high is not None else pol['high'],
                low=args.smoke_low if args.smoke_low is not None else pol['low']) if args.smoke_warning else None
    smoke = SmokeWarning(AlarmLogic(**spol), cls_id=1) if spol else None  # names {0: fire, 1: smoke} (asserted)
    two_tier = args.two_tier
    if two_tier and hold:
        raise SystemExit('--two-tier and --hold cannot be combined (the hold rule lost real fires at every setting, '
                         'research/alarm-strict-20261214/RESCORE2.md)')
    dpol = dict(pol, confirm=args.danger_confirm, high=args.danger_high) if two_tier else None
    danger = AlarmLogic(**dpol) if two_tier else None
    screens = ScreenFilter(args.screen_weights, det.device) if two_tier and not args.no_screen_filter else None
    alarm = danger if two_tier else logic  # the logic that raises the fire alarm
    sinks = AlarmSinks(args, out, log)
    view = View(args, fps) if (args.publish or args.show or args.record) else None
    log(dict(kind='run_start', source=str(args.source), live=live, fps_used=fps, fps_reported=reader.fps_reported,
             clock=clock, seed=args.seed, checkpoint_sha256=det.sha, gate_a=1.0 if gate else 0.0, gate_T=T90,
             policy=pol, device=str(det.device), half=det.half, cuda_graph=det.graph is not None, flicker_lag=prep.flick.L,
             **(dict(hold=hold.as_dict()) if hold else {}), **(dict(smoke_policy=spol) if spol else {}),
             **(dict(two_tier=True, danger_policy=dpol, screen_filter=screens is not None) if two_tier else {})))
    warnings, suspects, s_start = [], [], None
    cache_rows, pts, lat, episodes, i, t, t_start = [], [], [], [], 0, 0.0, time.time()
    shown, ep_peak, ep_snap, frame_times = [], 0.0, None, []
    try:
        while True:
            kind, frame, pos, prepped = prep.get()
            if kind == 'eof':
                break
            if kind == 'gap':  # stream lost: history is no longer causal-consistent
                logic.reset(); smoke and smoke.reset(); danger and danger.reset(); screens and screens.reset()
                log(dict(kind='stream_gap', frame=i)); continue
            t = pos if clock == 'pts' else (i / fps if clock == 'frames' else time.time() - t_start)
            t0 = time.perf_counter()
            x, fm, geo = prepped
            dets = det.to_native(det.infer(x, fm)[0], geo)
            if hold and not isinstance(logic, HeldAlarm):  # needs the frame size for the 640-pixel scale
                logic = HeldAlarm(logic, hold, IMG / max(frame.shape[:2]))
                alarm = logic
            sev, sboxes = smoke.step(t, dets) if smoke else (None, [])
            if sev == 'warning_start':
                info = dict(kind='warning_start', t=round(t, 3), frame=i,
                            boxes=[[round(v, 1) for v in b[:4]] + [round(b[4], 4)] for b in sboxes])
                log(info); sinks.emit('warning', info); w_start = t
            elif sev == 'warning_end':
                info = dict(kind='warning_end', start=round(w_start, 3), end=round(smoke.logic.last_seen, 3), frame=i)
                warnings.append(dict(start_s=info['start'], end_s=info['end'])); log(info)
            event, shown = logic.step(t, dets, sboxes) if hold else logic.step(t, dets)
            disp = shown
            if two_tier:  # logic = suspect tier (shown, no alarm); danger = the fire alarm
                if event == 'start':
                    s_start = t
                    info = dict(kind='suspect_start', t=round(t, 3), frame=i,
                                boxes=[[round(v, 1) for v in b[:4]] + [round(b[4], 4)] for b in shown])
                    log(info); sinks.emit('suspect', info)
                elif event == 'end':
                    suspects.append(dict(start_s=round(s_start, 3), end_s=round(logic.last_seen, 3)))
                    log(dict(kind='suspect_end', start=round(s_start, 3), end=round(logic.last_seen, 3), frame=i))
                event, shown = danger.step(t, screens(t, frame, dets) if screens else dets)
                disp = shown if danger.active else disp
            if hold and logic.held_event:
                log(dict(kind=logic.held_event, t=round(t, 3), frame=i,
                         **(dict(why=logic.why) if logic.held_event == 'released' else {}),
                         **(dict(start=round(logic.held_start, 3), end=round(logic.last_seen, 3))
                            if logic.held_event == 'held_end' else {})))
            lat.append(1000 * (time.perf_counter() - t0))
            frame_times.append(time.time())
            if args.cache_out:
                pts.append(round(pos, 6))
                cache_rows.append([i, [[round(v, 1) for v in d[:4]] + [round(d[4], 4), d[5]] for d in dets]])
            if alarm.active and shown:
                top = max(b[4] for b in shown)
                if top > ep_peak:
                    ep_peak, ep_snap = top, (frame, shown)
            if event == 'start':
                ep_peak, ep_snap = max(b[4] for b in shown), (frame, shown)
                info = dict(kind='alarm_start', t=round(t, 3), frame=i, score=round(ep_peak, 4),
                            boxes=[[round(v, 1) for v in b[:4]] + [round(b[4], 4)] for b in shown],
                            **(dict(why=logic.why, held_since=round(logic.logic.start, 3)) if hold else {}))
                log(info); sinks.emit('start', info)
                cv2.imwrite(str(out / f'alarm_{i:07d}_start.jpg'), draw(frame, shown, True, gate, 0, 0, args.title))
            elif event == 'end':
                info = dict(kind='alarm_end', start=round(alarm.start, 3), end=round(alarm.last_seen, 3), frame=i,
                            peak_score=round(ep_peak, 4))
                episodes.append(dict(start_s=info['start'], end_s=info['end'], peak=info['peak_score']))
                log(info); sinks.emit('end', info)
                if ep_snap is not None:
                    cv2.imwrite(str(out / f'alarm_{i:07d}_peak.jpg'), draw(ep_snap[0], ep_snap[1], True, gate, 0, 0, args.title))
                ep_peak, ep_snap = 0.0, None
            if view:
                recent = frame_times[-31:]
                cur_fps = (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) > 1 and recent[-1] > recent[0] else 0
                view.put((frame, disp, alarm.active, gate, cur_fps, reader.dropped, two_tier and logic.active))
                if view.quit:
                    break
            i += 1
            if args.max_seconds and time.time() - t_start > args.max_seconds:
                break
            if args.max_frames and i >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        reader.stop()
        if alarm.active:
            episodes.append(dict(start_s=round(alarm.start, 3), end_s=round(t, 3), peak=round(ep_peak, 4), open_at_exit=True))
        if two_tier and logic.active:
            suspects.append(dict(start_s=round(s_start, 3), end_s=round(t, 3), open_at_exit=True))
        if smoke and smoke.active:
            warnings.append(dict(start_s=round(w_start, 3), end_s=round(t, 3), open_at_exit=True))
        if view:
            view.close()
    wall = time.time() - t_start
    a = np.array(lat[30:] if len(lat) > 60 else lat) if lat else np.array([0.0])
    summary = dict(source=str(args.source), live=live, frames_processed=i, frames_dropped_by_reader=reader.dropped,
                   display_frames_dropped=(view.dropped + (view.pub.dropped if view.pub else 0)) if view else 0,
                   reconnects=reader.reconnects, wall_s=round(wall, 2),
                   processed_fps=round(i / wall, 2) if wall else None, source_fps=fps,
                   inference_latency_ms=dict(mean=round(float(a.mean()), 2), p50=round(float(np.percentile(a, 50)), 2),
                                             p95=round(float(np.percentile(a, 95)), 2), max=round(float(a.max()), 2),
                                             note='per frame: upload + network + top-k + alarm logic (flicker map and letterbox run in a parallel thread); first 30 frames excluded'),
                   real_time=bool(reader.dropped == 0 and (not live or i / wall >= 0.97 * fps)) if wall else None,
                   device=str(det.device), gpu=torch.cuda.get_device_name(0) if det.device.type == 'cuda' else None,
                   half=det.half, cuda_graph=det.graph is not None, seed=args.seed, checkpoint_sha256=det.sha,
                   gate_a=1.0 if gate else 0.0, gate_T=T90, policy=pol, clock=clock, episodes=episodes,
                   **(dict(hold=hold.as_dict()) if hold else {}),
                   **(dict(smoke_policy=spol, smoke_warnings=warnings) if spol else {}),
                   **(dict(two_tier=True, danger_policy=dpol, suspect_episodes=suspects,
                           screen_checks=screens.checks if screens else None) if two_tier else {}))
    (out / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    log(dict(kind='run_end', **{k: summary[k] for k in ('frames_processed', 'frames_dropped_by_reader', 'processed_fps', 'inference_latency_ms')}))
    if args.cache_out:
        doc = dict(video=Path(str(args.source)).name, fps=fps, frames=i, pts_s=pts, checkpoint=f's{args.seed}{"gate" if gate else ""}',
                   checkpoint_sha256=det.sha, conf_floor=FLOOR, imgsz=IMG, half=det.half,
                   gate=dict(a=1.0 if gate else 0.0, T=T90), detections=cache_rows)
        with gzip.open(args.cache_out, 'wt', encoding='utf-8') as fh:
            json.dump(doc, fh, separators=(',', ':'))
    return summary


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--source', required=True, help='rtsp://..., http://... (MJPEG), a video file, or a webcam index')
    p.add_argument('--fps', type=float, help='frame rate of the source (RTSP often reports a wrong one)')
    p.add_argument('--seed', choices=list(CHECKPOINTS), default='42')
    p.add_argument('--gate-off', action='store_true', help='a = 0: the plain baseline, with its own alarm policy')
    p.add_argument('--device', default='cuda', help='cuda or cpu')
    p.add_argument('--half', action='store_true', help='FP16 on CUDA (not the evaluated FP32 setting)')
    p.add_argument('--no-cuda-graph', action='store_true', help='plain eager forward (slower; same outputs)')
    p.add_argument('--clock', choices=['pts', 'frames', 'wall'], help='time base for the alarm logic (default: pts for files, frames for streams)')
    p.add_argument('--realtime', action='store_true', help='pace a file source at its frame rate')
    p.add_argument('--alarm-url', help='HTTP URL called when an alarm episode starts (e.g. the VMS alert API)')
    p.add_argument('--alarm-end-url', help='HTTP URL called when an episode ends')
    p.add_argument('--alarm-post', action='store_true', help='POST the event JSON instead of GET')
    p.add_argument('--milestone', help='HOST:PORT of a Milestone XProtect generic-event data source (default port 1234)')
    p.add_argument('--event-text', default='FIRE_CAM1')
    p.add_argument('--end-event-text', default='')
    p.add_argument('--publish', help='RTSP URL to publish the annotated stream to (needs an RTSP server, e.g. MediaMTX)')
    p.add_argument('--ffmpeg', default=str(Path.home() / 'Downloads/Fire/vms_tools/ffmpeg/ffmpeg-win-x86_64-v9.0.2.exe'))
    p.add_argument('--view-width', type=int, default=1280)
    p.add_argument('--record', help='also write the annotated video to this MP4')
    p.add_argument('--show', action='store_true', help='open a local window (q to quit)')
    p.add_argument('--title', default='Home Fire | YOLO26n-P2 + flicker gate')
    p.add_argument('--silent', action='store_true')
    p.add_argument('--out', default='output/vms_demo')
    p.add_argument('--cache-out', help='write all detections in the video-stage cache format (parity checks)')
    p.add_argument('--hold', action='store_true', help='good-fire hold rule (alarm_hold.py): alarm only when a fire '
                   'track is big or growing; small steady fire is logged as held. Off by default')
    p.add_argument('--smoke-warning', action='store_true', help='smoke alone raises a warning (never an alarm); with '
                   '--hold, smoke on or near a held fire releases it as an alarm. Off by default')
    p.add_argument('--smoke-high', type=float, help='smoke warning start threshold (default: the fire policy high)')
    p.add_argument('--smoke-low', type=float, help='smoke warning keep threshold (default: the fire policy low)')
    p.add_argument('--warning-url', help='HTTP URL called when a smoke warning starts')
    p.add_argument('--hold-size', type=float, default=HoldParams.size_px, help='size trigger, px at 640')
    p.add_argument('--hold-factor', type=float, default=HoldParams.factor, help='growth factor')
    p.add_argument('--hold-window', type=float, default=HoldParams.window, help='growth window, s')
    p.add_argument('--hold-persist', type=float, default=HoldParams.persist, help='growth must hold this many s')
    p.add_argument('--hold-gap', type=float, default=HoldParams.gap, help='a fire track survives misses up to this many s')
    p.add_argument('--two-tier', action='store_true', help='the policy above only shows "suspected fire" boxes; the '
                   'fire alarm needs --danger-confirm / --danger-high after the screen filter (TWOTIER_V3.md)')
    p.add_argument('--danger-confirm', type=float, default=DANGER['confirm'], help='danger: seconds of continuous hits')
    p.add_argument('--danger-high', type=float, default=DANGER['high'], help='danger: start threshold')
    p.add_argument('--no-screen-filter', action='store_true', help='two-tier without the COCO screen filter')
    p.add_argument('--screen-weights', default=str(SCREEN_WEIGHTS), help='COCO detector for the screen filter')
    p.add_argument('--suspect-url', help='HTTP URL called when a suspect episode starts (two-tier)')
    p.add_argument('--max-seconds', type=float)
    p.add_argument('--max-frames', type=int)
    return p.parse_args(argv)


def main(argv=None):
    run(parse(argv))


if __name__ == '__main__':
    main()
