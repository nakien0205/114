# Shipped fire + smoke detector (mneg), 16 Dec 2026

Plain YOLO26n-P2 fine-tuned on the owner's home videos mixed with the combined data plus owner-reviewed mined
negatives (`last.pt`, fine-tune seeds 42 and 2026). Classes: fire, smoke.

| file | SHA-256 |
|---|---|
| `mneg_42_last.pt` | `baf45bb0444f38b9cebaf81eb65e4609ea6217c4769bbf02e1c48d7c11dfffba` |
| `mneg_2026_last.pt` | `d1e3c76b1a23670f6ba8b51416954ca3bd87450f6f9a272ca8bb684e52b4c8a5` |

Run it with the two-tier alarm (danger = fire score 0.60 held 0.5 s, after a stock COCO screen filter):

    python scripts/vms_demo.py --source <video or rtsp> --two-tier

Code: `src/fire_warning/vms_demo.py` (demo), `alarm_hold.py` (alarm logic), `flicker_gate.py` (training-free flicker
gate); test `tests/warning/test_two_tier.py`. The COCO screen detector `yolo26m.pt` downloads on first use.

On development videos the model never trained on, false fire alarms fell from 71 to 18 (both seeds together) with the
two-tier rule; real fire alarmed 59 of 68 (60 before). Known weak cases: real Christmas lights, LED candles, candles in
a dark room, and a screen the COCO filter misses (e.g. a phone held in a hand).
