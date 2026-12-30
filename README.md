# Fire and Smoke Early Warning Research

Research code for tiny fire/smoke detection and video warning.

**Final system.** A home-only, fixed-camera fire warning prototype. It supplements certified smoke and heat detectors and must never replace them. It has five parts:

1. **YOLO26n-P2-FT**: plain YOLO26n-P2, fine-tuned on home videos, combined Home Fire + D-Fire images and mined fire-free frames. This is also the baseline.
2. **LFG-v1**: a learned flicker gate with 433 parameters inside the Detect head. It uses recent flicker, pooled to strides 4/8/16/32, to shift the fire score of each location before the top-300 selection. Boxes and smoke scores are unchanged.
3. **Two-tier alarm**: an amber "suspected fire" tier, and a red alarm that needs a fire score of at least 0.60 for 1.0 s.
4. **COCO screen filter**: a stock `yolo26m` finds TVs, laptops and phones, and fire boxes inside them cannot raise the red alarm.
5. **SC-35**: the hits that start a red alarm must lie within 35% of the larger box diagonal of the same current box.

### Names

The report and the code use different names for the same things.

| Report | Code and files |
|---|---|
| YOLO26n-P2-FT | `mneg` (`models/mneg/mneg_{42,2026}_last.pt`), `--gate off` |
| LFG-v1 | `flicker1` / flicker 1 (`models/mneg/flicker1_{42,2026}.pt`), `--gate flicker1`, the default |
| LFG-v2 | `flicker2` / flicker 2 (weights not in this repository) |
| HTFG (hand-tuned flicker gate) | fixed gate (`src/fire_warning/flicker_gate.py`), `--gate fixed` |
| SC-35 | `--danger-location`, on by default with `flicker1` |

### Results, including the failures

Pairs are seed 42 / seed 2026. More numbers and limits are in [claims and evidence](docs/claims.md).

| Evaluation | LFG-v1 against YOLO26n-P2-FT | Verdict |
|---|---|---|
| Home validation, recall at ≤ 10/643 false-alarm frames | 56.96 / 57.82% against 51.18 / 52.25%; fire AP50 falls by 7.85 / 5.82 points | Pass |
| External Test Set, 13 videos | 139 / 132 against 109 / 106 of 317 fire boxes | Pass |
| MIVIA, 28 videos | 235 / 264 against 307 / 295 of 457 fire boxes | **Fail** |
| Online distractors, 43 clips, same 1.0 s wait | False alarms on 5 / 8 against 6 / 7 of 35 fire-free clips | No clear difference |
| Two-Room Holdout, 12 clips | 1,321 / 1,317 against 1,136 / 1,127 of 1,650 fire boxes | Pass, descriptive only |
| Four more external video sets, matched false-alarm rate | Below the baseline on three of four | Mostly worse |
| Time to the first correct fire box, 24 videos | Slower than the baseline under the rule fixed beforehand | **Not faster** |
| Classroom TV test (earlier system: HTFG, 0.5 s wait, no SC-35) | 20 / 22 false alarm episodes on 6 fire-free clips | **Fail** |

- **LFG-v1 was chosen as the main model after the Two-Room Holdout results were seen.** LFG-v2 was the arm that decided that test, and it passed. The result therefore cannot confirm the choice of LFG-v1.
- The untrained HTFG also passed the Two-Room Holdout, so that test does not show that learning was necessary.
- On the development clips used to tune the alarm, false red alarms fell from 71 to 3 (both seeds together) and 63 of 68 real fires alarmed. This is development evidence only.
- The earlier proposal, co-attention SRC + HTFG, **failed** on MIVIA: recall 58.4 / 42.0% against 67.2 / 64.6% for the baseline, with 2 false episodes on seed 2026. None of the ten spatial, pyramid, wavelet and attention modules passed the selection rule.
- "Ultra-early" means finding a flame while it is still tiny. It does not mean a faster alarm than the baseline.

Start with [claims and evidence](docs/claims.md). Each supported statement points to its command, configuration, and saved result. See [data](docs/data.md) for the dataset identity and interpretation limits.

## Layout

```text
configs/       Runtime templates, model definitions, experiment settings
docs/          Methods, claim-to-result guide, reproduction instructions
experiments/   Frozen experiment source and notebooks
models/        Final detector and LFG-v1 weights (seeds 42 and 2026)
requirements/  Platform lock and optional dependencies
results/       Selected machine-readable results and provenance
scripts/       Training, evaluation, verification, and reproduction commands
src/           Maintained dataset, detector, and warning packages
tests/         CPU smoke tests and warning regressions
```

## Setup

Use Python 3.11. [Reproduction instructions](docs/reproducibility.md) distinguish the maintenance environment from historical training/replay environments.

```powershell
python -m venv .venv
# Use the environment's Python executable below.
python -m pip install -r requirements/locks/windows-py311-cu128.txt
python -m pip install --no-deps -e .
```

The supplied lock targets Windows and CUDA 12.8. Other platforms require a separately resolved environment; do not reuse it as the Kaggle training lock.

## Commands

```powershell
python scripts/train.py --help
python scripts/evaluate.py --help
python scripts/infer.py --help
python scripts/run_pipeline.py --help
python scripts/verify_dataset.py --help
python scripts/warning.py --help
```

Runtime defaults live in [configs/runtime.yaml](configs/runtime.yaml). Edit [configs/data.yaml](configs/data.yaml) for your dataset or pass an explicit experiment YAML. General defaults are not the recipe for every frozen experiment.

## Verify a result

```powershell
python scripts/reproduce_table.py --check
python scripts/check_evidence.py
python -m pytest -q
```

The first command rebuilds the five-run combined60 table from saved scored summaries. It does not repeat training, inference, or raw-prediction scoring. Full-run inputs and remaining reproduction gaps are documented in [claims and evidence](docs/claims.md).

Use `python scripts/check_evidence.py --require-tracked` before preparing a shared commit. It checks inclusion and file identity, not scientific validity or full dependency closure.

## Run the final system

```powershell
python scripts/vms_demo.py --source "path/to/video.mp4"
python scripts/vms_demo.py --source "rtsp://host:8554/cam1" --fps 30
```

The defaults are the final system with seed 42. Use `--seed 2026` for the other seed, `--gate off` for the baseline and `--device cpu` without a GPU. `--gate off` and `--gate fixed` use the single-tier alarm unless `--two-tier` is given. `yolo26m.pt` downloads on first use. See [the weights and alarm settings](models/mneg/README.md).

## Final models

All weights below are in [models/mneg](models/mneg/), and the demo checks their SHA-256 before loading.

| Model | Training | Files |
|---|---|---|
| YOLO26n-P2-FT | Stage 1: 120 epochs on combined Home Fire + D-Fire. Stage 2: 30 epochs, 640 px, batch 8, AdamW, lr 1e-4, with 50% home, 40% combined and 10% mined fire-free frames per epoch. The last epoch is used. | `mneg_{42,2026}_last.pt` |
| LFG-v1 | The detector is frozen. The gate is trained with a ranking loss on MmodalFire, which shows one fixed CCTV scene. | `flicker1_{42,2026}.pt` |

LFG-v2 and the ten compared modules are not published here.

## Demo UI

<!-- UI repo link: replace if the UI moves to its own repository -->
The web demo, Fire Detection Studio, is a separate repository: [Nhanhaiho/114_UI_UX](https://github.com/Nhanhaiho/114_UI_UX) (folder `fire-detection-demo/`: FastAPI backend, React frontend). See that repository's README for setup. As of 30 Dec 2026, its public model notes describe an earlier SRC checkpoint, not the final system above.

[src/fire_warning](src/fire_warning/) also holds an older Streamlit warning prototype. It accepts only its 12 Oct baseline checkpoint, which is not in this repository, so it does not run the final models. Usage: [warning prototype](docs/warning-prototype.md).

## Reproduce the thesis results

This repository runs the final system. It does not contain everything needed to repeat the thesis evaluations. The frozen protocols, training notebooks, scoring scripts and full reports are kept locally and are available on request. The test videos are not redistributed. Environments and limits: [reproducibility](docs/reproducibility.md).

The test sets have already been used. Do not rerun them to change a result or to tune the system.

## Research boundaries

Still-image AP does not establish warning delay or video false alarms/hour. Source splits are not verified independent scenes. Previously examined video studies are exploratory. No reliable ultra-early smoke timing or physical edge-device performance is established.

See the [experiment index](docs/research-index.md), [repository map](docs/repository-map.md), and [LICENSE](LICENSE). External dependencies and datasets retain their own licenses; the Ultralytics code and YOLO models are released under AGPL-3.0. [CITATION.cff](CITATION.cff) intentionally leaves author/institution fields blank for now; it is not yet a validated release citation.
