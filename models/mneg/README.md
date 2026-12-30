# Final detector and flicker gate weights

- `mneg` is **YOLO26n-P2-FT** in the report: plain YOLO26n-P2 fine-tuned on our home videos mixed with the combined
  data plus manually reviewed mined negatives (`last.pt`, fine-tune seeds 42 and 2026). Classes: fire, smoke.
- `flicker1` is **LFG-v1** in the report: the learned flicker gate in the Detect head (433 parameters, one file per
  detector seed).
- The fixed gate is **HTFG** in the report. It has no weights. `flicker2` (**LFG-v2**) is not in this folder.

| file | SHA-256 |
|---|---|
| `mneg_42_last.pt` | `baf45bb0444f38b9cebaf81eb65e4609ea6217c4769bbf02e1c48d7c11dfffba` |
| `mneg_2026_last.pt` | `d1e3c76b1a23670f6ba8b51416954ca3bd87450f6f9a272ca8bb684e52b4c8a5` |
| `flicker1_42.pt` | `04dad65a9bd040f7f2d2b05d4c18f4546052d2bf619014817908fcf31927e5c6` |
| `flicker1_2026.pt` | `d0594e3a0beb89faaeb6d7daca9f00bbbc2e4f71092e83c8c6731410524d1edb` |

We chose LFG-v1 as the main model on 26 Dec 2026, after seeing the Two-Room Holdout results. LFG-v2 was the arm that
decided that test, so the test does not confirm this choice. LFG-v1 failed on the MIVIA test set. LFG-v1 has been the demo's
default since then.

LFG-v1 defaults to the two-tier alarm with the COCO screen filter and 35% location matching (**SC-35** in the report).
The red alarm needs a fire score of at least 0.60 in each of four 0.25 s intervals. Each interval
must include a box centered within 35% of the larger box diagonal of the same current detection.
This check only affects the start of the red alarm. Amber warnings and alarm release are unchanged.

    python scripts/vms_demo.py --source <video or rtsp>

Use `--no-danger-location` to reproduce the earlier LFG-v1 two-tier policy, or `--no-two-tier` for the old
single-tier mode without screen filtering. The fixed and off gates retain their previous defaults.
Use `--gate fixed --two-tier` or `--gate off --two-tier` for their 0.5 s danger policy.

Code: `src/fire_warning/vms_demo.py` (demo), `alarm_hold.py` (alarm logic), `learned_gate.py` (LFG-v1),
`flicker_gate.py` (HTFG); test: `tests/warning/test_two_tier.py`. The COCO screen detector `yolo26m.pt` downloads on first use.

With the **fixed gate** (HTFG, 0.5 s wait), on development videos the detector never trained on, false fire alarms fell from
71 to 18 (both seeds together) with the two-tier rule; real fire alarmed 59 of 68 (60 before).
With LFG-v1, the 1.0 s wait and SC-35, false fire alarms on the same clips were 3 (0 on seed 42, 3 on seed 2026) and real fire
alarmed 63 of 68. These clips were used to tune the alarm, so this is development evidence only.

Known weak cases: real Christmas lights, LED candles, candles in a dark room, and a screen the COCO filter misses (e.g. a phone held in a hand).
