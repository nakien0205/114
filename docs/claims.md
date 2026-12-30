# Claims and evidence

The final system is YOLO26n-P2-FT + LFG-v1 + a two-tier alarm + a COCO screen filter + SC-35. The [README](../README.md#names) maps these report names to the code names. F01–F12 below record the final system's results, including the failures. C01–C04 are older development results that can be checked from this repository. L01–L06 are the earlier flicker and SRC studies.

## Final system

These numbers are taken from the final thesis report. Their protocols, scoring scripts and raw outputs are kept locally and are available on request, so this repository alone cannot reproduce them. Pairs are seed 42 / seed 2026. "Baseline" is YOLO26n-P2-FT.

| ID | Statement | Evidence type |
|---|---|---|
| F01 | On home validation (1,107 frames, at most 10 of 643 fire-free frames with a false alarm), LFG-v1 raises recall from 51.18 / 52.25% to 56.96 / 57.82%, and tiny and small recall also rise on both seeds. Fire AP50 falls by 7.85 / 5.82 points. | Validation, reused across studies |
| F02 | Of 12 candidate modules, only LFG-v1 and LFG-v2 pass the two-seed selection rule. All ten spatial, pyramid, wavelet and attention modules fail, and HTFG misses the small-fire part. Repeating the full baseline training lowers recall by 6.64 / 7.07 points, so small differences between separately trained detectors are weak evidence. | Validation |
| F03 | On the External Test Set (13 videos), LFG-v1 finds 139 / 132 of 317 fire boxes against 109 / 106, tiny 34 / 35 against 21 / 22 of 134, small 53 / 45 against 34 / 35 of 105. AP50 falls by 4.4 / 2.2 points. **Pass.** 10 of the extra tiny boxes come from one video. | Frozen run on a set already used in earlier evaluations |
| F04 | On MIVIA (28 videos), LFG-v1 finds 235 / 264 of 457 fire boxes against 307 / 295, tiny 7 / 7 against 8 / 8 of 21, small 66 / 78 against 83 / 84 of 121. AP50 falls by 10.2 / 6.4 points. **Fail.** Without the moving-smoke video fire16 it still loses (263 / 274). | Frozen run on a set already used in earlier evaluations |
| F05 | On 43 online clips at the same 1.0 s wait, LFG-v1 is not clearly different from the baseline (false alarms on 5 / 8 against 6 / 7 of 35 fire-free clips; 6 / 7 against 7 / 6 of 8 real fires). LFG-v2 is better on false alarms (5 / 4). | Frozen test, scored once |
| F06 | On the Two-Room Holdout Test (12 clips), the deciding arm LFG-v2 **passes** (1,303 / 1,282 against 1,136 / 1,127 of 1,650 boxes). LFG-v1 (1,321 / 1,317) and the untrained HTFG (1,278 / 1,243) also pass as descriptive arms, so the test does not show that learning was necessary. AP50 falls from 77.14 / 75.78% to 67.75 / 67.58% with LFG-v1. The median alarm is later: 1.83 s against 1.38 s, partly because LFG-v1 waits 1.0 s and the baseline 0.5 s. Six planned sample minimums were missed, and only the small-fire gain clears zero under video bootstrapping. | Frozen test, scored once |
| F07 | **LFG-v1 was chosen as the main model after the F06 results were seen.** F06 cannot confirm that choice, and no untouched test set remained for it. LFG-v2 was better in F05 and in F08 at a matched false-alarm rate. It is not claimed that LFG-v1 is better in general. | Disclosure |
| F08 | On four more external video sets (97 videos) at a matched false-alarm rate, LFG-v1 is **below the baseline on three**. Mean recall at preset thresholds is 49.5% for LFG-v1 and 37.5% for LFG-v2, against 54.7% for the baseline. A still camera, which the gate assumes, was confirmed in only 47 of the 97 videos. | Descriptive |
| F09 | LFG-v1 does **not** box new fires sooner. Under the rule fixed beforehand it was slower than the baseline on 24 fire-start videos, and no model of ours was first. | Descriptive, reused videos |
| F10 | On 105 development clips, false red alarms on clean clips fell from 71 (HTFG, single tier) to 18 (two-tier + screen filter, HTFG) to 5 (LFG-v1, 1.0 s wait) to 3 (with SC-35). Real fires alarmed: 60, 59, 63 and 63 of 68. Both seeds are added together. The remaining false alarms come from a real Christmas tree and an LED candle. | Development clips, also used to tune the alarm |
| F11 | The classroom TV test **failed**: 20 / 22 false alarm episodes, with alarms on 5 of 6 fire-free clips. It used the earlier system (HTFG, 0.5 s wait, no SC-35). A fine-tuned screen detector and two crop verifiers also failed. | Frozen test, scored once; development for the alternatives |
| F12 | On an emulated weak CPU, LFG-v1 costs 10–23% more time than the baseline and runs at 6.3 / 11.0 / 11.4 FPS on 1 / 2 / 4 threads. The alarm rule breaks at 3 FPS. The screen filter is the bottleneck, at 0.5–1.1 s per check. | Benchmark on a cloud Xeon, not a physical mini-PC |

The live Agent DVR test used HTFG with the earlier single-tier alarm. The final system was checked on recorded clips and cached detections, not on a live camera. Smoke was not evaluated on onset video.

## Older results that can be checked here

| ID | Supported statement | Command | Configuration / inputs | Result |
|---|---|---|---|---|
| C01 | In the common combined60 local replay, adaptive seed2026 has higher tiny-fire and overall AP, but lower historical small-fire AP, than plain seed2026. | `python scripts/reproduce_table.py --check` | [Effective training arguments](../configs/experiments/combined60/), [replay runtime/protocol](../results/combined60/replay-runtime-protocol.json), per-run saved summaries | [comparison.csv](../results/combined60/comparison.csv) |
| C02 | In that replay, dense seed2026 has lower tiny-fire, historical small-fire, and overall AP than plain seed2026. | `python scripts/reproduce_table.py --check` | Same combined60 inputs and runtime; dense changes neck/initialization recipe. | [comparison.csv](../results/combined60/comparison.csv) |
| C03 | The combined60 plain baseline has only one completed seed. Plain seed42 failed before training. | `python scripts/check_evidence.py` checks file identities only. | [Saved archive record](../results/combined60/archive-audit.json) | Five completed run summaries; no plain seed42 score is imputed. |
| C04 | The FLAME-inspired confirmation arms produced no confirmed fire localization in the saved single-clip case study. | No portable full-video reproduction is claimed for this snapshot. | [Case-study specification](../experiments/flame_case_study/video12-study.json); original video and prediction caches remain external. | [evaluation.json](../results/flame_case_study/evaluation.json), [summary.json](../results/flame_case_study/summary.json) |

`reproduce_table.py` rebuilds all 19 columns from the saved scored summaries and compares them with the preserved CSV. It does not rerun neural inference or recompute AP from raw predictions. Repeating the full combined60 validation still requires the exact checkpoints, original validation images, raw/runtime support, and the recorded local environment. The [experiment notebooks](research-index.md) are training source snapshots, not evidence that a new run has been performed.

The common seed supports descriptive point comparisons. It does not establish statistical significance, repeatability, independent-event generalization, or earlier reliable warnings. Historical small-fire AP includes tiny. Still-image false boxes and alarm images are not video incidents per hour.

The original 10/12-by-3-seconds video target is not demonstrated by the retained evidence. No smoke-onset timing or physical edge-device performance claim is established here.

## Earlier flicker and SRC studies

These statements were written before the final system was chosen. They rest on files in the local `research/` folder, which is not part of the shared repository; they are available on request. Paths below are relative to `research/`. The flicker gate here is HTFG, and the friend's test set is the External Test Set. Each is validation, development or single frozen-test evidence. The flicker gate's test run (frozen in `flicker-check-20261126/FROZEN_TEST.md`, run once on 26 Nov; results in `flicker-check-20261126/test/REPORT.md`) is descriptive, because the test set was already spent: early localized warnings 2 → 3 of 12 and alarmed videos 6–7 → 8 on both seeds, with small absolute gains and no noise floor.

| ID | Supported statement | Command | Configuration / inputs | Result |
|---|---|---|---|---|
| L01 | **Test set, run once on 21 Nov.** The frozen plain YOLO26n-P2 + mixed + negatives detector (seed 42, 640 px, 0.30 / 0.20 / 0.5 s) gave early localized warnings in 2/12 scorable friend's test videos, alarms in 6/12, and tiny-flame recall 4/134. The 10/12 target is not met. | `home-videos-split-20261117/test-stage/cache_test.py`, `score_test.py`, `ap_test.py` | Frozen before inference in `home-videos-split-20261117/test-stage/FROZEN.md` | `home-videos-split-20261117/test-stage/REPORT.md` |
| L02 | **Validation.** Glance-and-zoom v1 does not beat plain P2 on home validation. Its candidate head scores tiny home fires about 0.01–0.03 against a 0.10 trigger. About half its combined-validation fire-AP gain came from crop training. | `screen_eval.py`, `compare_screen.py`, `diag_candidates.py` | 5k screen `80d49735…`, seeds 42 and 2026, plaincrops ablation | `glance-zoom-screen-20261125/RESULTS_SCREEN1.md`, `RESULTS_ABLATION.md`, `eval/native_home/SUMMARY.md` |
| L03 | **Validation.** On native home validation (1,107 frames), the training-free in-network flicker-pyramid gate (a = 1, T90, fixed before scoring) raises recall at ≤ 10/643 alarm frames from 52.25 to 55.03 (seed 2026) and from 51.18 to 54.18 (seed 42), and tiny recall from 52.45 to 55.62 and from 51.01 to 55.04. The comparison is paired. | `python eval_gate.py <maps_dir> <dets_dir> <out_json>` | Flicker maps from `flicker_maps.py`; plain + mixed + negatives `last.pt`, hashes as in `mixedneg-eval/SHA256SUMS.txt` | `flicker-check-20261126/eval_gate.json`, `RESULTS.md` |
| L04 | **Development replay.** Under the unchanged `video-stage/replay.py` grid and selection rule, the gate cuts the median first-alarm delay from 1.50 to 0.27 s (seed 42) and from 0.87 to 0.27 s (seed 2026), with 0 false episodes. | `cache_video_gate.py`, then `replay_compare.py <cache> <out>` | 6 fire and 2 fire-free development videos from the validation scenes | `flicker-check-20261126/replay/replay_compare.json` |
| L05 | **Speed.** TensorRT FP16 on the laptop RTX 4060 with trained seed-2026 weights: plain P2 3.918 ms, gated 4.122 ms median (+0.20 ms). | `python trt_gate_latency.py <maps_dir> <out>` | Both engines built by the same script from ONNX | `flicker-check-20261126/trt_latency.json` |
| L06 | **Test set, run once on 27 Nov.** The earlier proposal, co-attention SRC + HTFG, **failed** on MIVIA against the baseline: recall 58.4 / 42.0% against 67.2 / 64.6%, tiny 6 / 2 against 8 / 8 of 21, small 80 / 59 against 83 / 84 of 121, alarms about 0.5 s later, and 2 false episodes on seed 2026 where the baseline had none in 62.6 min. HTFG raised every recall measure for SRC, but by less than SRC's seed-to-seed gap, and it lowered AP50–95. | `mivia-test-20261127/run_mivia.sh` | Frozen before inference in `mivia-test-20261127/FROZEN_MIVIA.md`; SRC checkpoints SHA-256 `0e4be99c…629d` / `f0596c33…575f` | `mivia-test-20261127/REPORT.md`, `test/COMPARE.md` |

Limits of L03–L05:
- The 8-video bootstrap intervals of the L03 gain touch zero: +2.3 [0.0, +5.3] and +2.5 [−0.3, +5.6].
- Small recall improves on one seed only, and AP does not change.
- L04 rests on 2–3 videos; the same 3 of 6 fire videos alarm in every arm. The development videos come from the validation scenes, so L03 and L04 are not independent.
- Without the 0.5 s confirmation the gate adds short false episodes.
- The native-frame measure in L03 is not comparable with the 43.3% / 43.7% reported on the 640 exports in `mixedneg-eval/`.
- Flicker assumes a still camera. Whether the friend's test videos 7–13 are handheld is unconfirmed.
- Gating after the detector is prior art (FLAME, Gragnaniello et al. 2025). Only the in-network placement is a new combination.
- The friend's test set has also been scored descriptively for external models and fair-study designs, so a later test run there is not a first look.
