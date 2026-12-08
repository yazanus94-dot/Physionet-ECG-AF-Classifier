# ECG Rhythm Classification — PhysioNet/CinC 2017-Style Pipeline

[![CI](https://github.com/yazanus94-dot/Physionet-ECG-AF-Classifier/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/yazanus94-dot/Physionet-ECG-AF-Classifier/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)

A reproducible, end-to-end pipeline that classifies single-lead ECG recordings  
as **Normal / Atrial Fibrillation (AF) / Other rhythm**, following the task and  
scoring rule of the  
[PhysioNet/Computing in Cardiology Challenge 2017](https://physionet.org/content/challenge-2017/1.0.0/).

> **Honest scope statement.** This is a self-directed portfolio project. It is  
> **not** an official Challenge entry, has no official placement, and the  
> headline score below comes from **synthetic** data. Real-data metrics must be  
> produced by running `ecgaf train` against the public training set. Synthetic  
> results are a code/wiring check, not clinical validation.

Author: **Yazan Aljabari** — Biomedical Engineer  
[GitHub](https://github.com/yazanus94-dot) · [LinkedIn](https://linkedin.com/in/yazan-aljabari-878202139)

## Project Overview

This repository provides an end-to-end, reproducible pipeline for classifying single-lead ECG recordings into Normal, Atrial Fibrillation (AF), or Other rhythm following the PhysioNet/CinC Challenge 2017 task. The pipeline performs band-pass filtering, R-peak detection, HRV/spectral feature extraction, and class-balanced Random Forest evaluation with out-of-fold predictions and the official Challenge scoring rule (mean of Normal/AF/Other F1 scores).

The synthetic demonstration runs fully offline; real-data evaluation requires downloading the public PhysioNet training set and running `ecgaf train`. Synthetic results are a code/wiring check — they are **not** clinical validation.

## Technical Architecture

- **Preprocessing:** Zero-phase Butterworth band-pass (0.5–40 Hz) and median/IQR normalisation.
- **R-peak detection:** Simplified Pan-Tompkins (5–15 Hz band-pass → derivative → squaring → integration → adaptive threshold → refinement).
- **Features:** 30 HRV/spectral/quality descriptors (RR statistics, Poincaré SD1/SD2, entropy, ectopy, 4–9 Hz f-wave power, spectral entropy, kurtosis/skew).
- **Model:** Class-balanced Random Forest (`n_estimators=400`, `min_samples_leaf=2`, `class_weight="balanced"`) with stratified 5-fold out-of-fold evaluation.
- **Scoring:** Unweighted mean of Normal/AF/Other F1 scores (official Challenge rule).
- **IO:** Loader for PhysioNet 2017 `.mat` + `.hea` + `REFERENCE.csv` files.
- **Demo:** Physiologically motivated ECG simulator for offline tests (synthetic fixtures only).
- **CLI:** `demo` (synthetic, offline) and `train` (real data) commands.

## Repository layout

```text
.
├── .github/workflows/ci.yml
├── archive/physionet-ecg-af-classifier.zip   # original import snapshot
├── data/                                     # dataset mount point (data not committed)
├── docs/                                     # project report and figures
├── reports/demo/                             # committed synthetic demo outputs
├── scripts/download_physionet2017.py         # fetches the public dataset
├── src/ecgaf/                                # package
├── tests/                                    # 14 pytest tests
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

The original ZIP was inspected for unsafe paths and symlinks before extraction. It is retained under `archive/` only as an import snapshot; the maintained source lives in `src/`, `tests/`, and `scripts/`.

## Data provenance

The pipeline is designed for the **public** PhysioNet/CinC Challenge 2017 training set. The dataset is **not redistributed** in this repository. The download script fetches it from PhysioNet:

```bash
python scripts/download_physionet2017.py   # ~100 MB
```

Citations:

- Clifford GD, Liu C, Moody B, et al. *AF Classification from a Short Single Lead ECG Recording: The PhysioNet/Computing in Cardiology Challenge 2017.* Computing in Cardiology 2017; 44.
- Goldberger A, et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 101(23), 2000.

Records labelled noisy (`~`) are excluded by default, matching the original three-class scoring. Do not commit downloaded data; `data/*` is git-ignored.

## Installation

```bash
git clone https://github.com/yazanus94-dot/Physionet-ECG-AF-Classifier.git
cd Physionet-ECG-AF-Classifier

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements-dev.txt
pip install -e .
```

Runtime dependencies: `numpy>=1.26`, `scipy>=1.11`, `pandas>=2.0`, `scikit-learn>=1.4`, `matplotlib>=3.8`. Python 3.10+ is supported.

## Run in 3 Commands

1. **Install dependencies**  
   `pip install -r requirements.txt` (or `pip install -e .`)

2. **Execute the pipeline on synthetic demo data**  
   `python -m ecgaf.cli demo --n-per-class 60`

3. **Run pytest**  
   `pytest -q`

## Usage

### Synthetic end-to-end demo (offline, no credentials)

```bash
python -m ecgaf.cli demo                  # 150 records/class → reports/demo/
python -m ecgaf.cli demo --n-per-class 60
```

### Real PhysioNet 2017 training data

```bash
python scripts/download_physionet2017.py
python -m ecgaf.cli train --data data/training2017
# → reports/physionet2017/metrics.json, confusion_matrix.png, feature_importance.png
```

### Tests and lint

```bash
pytest -q
ruff check src tests scripts
```

## Methodology

1. **Preprocessing:** 4th-order zero-phase Butterworth band-pass (0.5–40 Hz)
   removes baseline wander and high-frequency noise; median/IQR normalisation
   makes the features gain-invariant.
2. **R-peak detection:** 5–15 Hz band-pass, derivative, squaring, 120 ms moving
   integration, 99th-percentile adaptive threshold, then refinement to the local
   maximum. Wide ectopic beats can be missed; this is a documented limitation.
3. **Features:** 30 descriptors covering heart-rate variability, Poincaré
   geometry, RR entropy/turning points, ectopy, long pauses, 4–9 Hz f-wave
   power, spectral entropy, signal shape, and QRS amplitude variability.
4. **Model:** `RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
   class_weight="balanced")`.
5. **Evaluation:** stratified k-fold `cross_val_predict`, so no record is scored
   by a model that saw it. The Challenge score is the unweighted mean of the
   Normal, AF, and Other F1 scores. Flat/dead leads are mapped to finite zeros
   so one bad record cannot break a batch.

## Results

| Dataset | F1 Normal | F1 AF | F1 Other | Challenge score |
|---|---|---|---|---|
| Synthetic, 450 records, 5-fold CV | 0.93 | 0.95 | 0.88 | **0.92** |
| **PhysioNet/CinC 2017 training set (5-fold CV)** | _run `ecgaf train`_ | _run_ | _run_ | _run_ |

The synthetic score only shows that the pipeline runs end-to-end. Synthetic
records are intentionally easier than real ECGs, and this project makes **no
clinical or real-world performance claim** from that number. Top 2017 teams
scored roughly 0.8 on the hidden test set; no hidden-test score is claimed here.

![Example ECG with detected R peaks](docs/images/example_ecg.png)
![Confusion matrix](docs/images/confusion_matrix.png)

## Tests and CI

Local verification (Python 3.12):

```text
14 passed
ruff: All checks passed
demo: 450 synthetic records, challenge_score = 0.9216
```

GitHub Actions runs lint, pytest, and the synthetic demo on Python 3.10, 3.11,
and 3.12. Test coverage includes filter behaviour, gain invariance, peak-detector
recall/precision on a signal with known R positions, feature completeness,
scoring maths checked by hand, the PhysioNet loader, `max_records`, absent-class
scoring, flat-lead handling, and an end-to-end above-chance check.

## Limitations

1. Wide ectopic beats can be missed by the 5–15 Hz QRS detector; a wavelet or
   adaptive-band detector would improve recall.
2. No P-wave or waveform-level features and no deep learning. Competitive
   entries used CNN/RNN models on raw signal or spectrograms; this is an
   interpretable classical baseline.
3. The noisy class (`~`) is excluded, as in the original three-class scoring.
4. One Random Forest configuration, no hyper-parameter search, and no
   hidden-test-set score.
5. Real-data results are not included until the public training set is
   downloaded and `ecgaf train` is run.
6. Synthetic ECG is a testing/demo aid, not clinical validation or synthetic
   patient data suitable for clinical use.

## Reproducibility

- Tests: 14 pytest tests covering filter behaviour, gain invariance, peak-detector recall/precision on a signal with known R positions, feature completeness, scoring maths checked by hand, the PhysioNet loader, `max_records`, absent-class scoring, flat-lead handling, and an end-to-end above-chance check.
- CI: GitHub Actions runs lint, pytest, and the synthetic demo on Python 3.10, 3.11, and 3.12.
- Local verification (Python 3.12): `14 passed`, `ruff: All checks passed`, `demo: 450 synthetic records, challenge_score = 0.9216`.

## License

MIT — see [LICENSE](LICENSE). The PhysioNet dataset is governed by its own PhysioNet terms and is not redistributed here.
