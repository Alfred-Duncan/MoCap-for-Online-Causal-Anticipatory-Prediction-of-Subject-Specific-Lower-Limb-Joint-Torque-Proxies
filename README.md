# MoCap for Online Causal Anticipatory Prediction of Subject-Specific Lower-Limb Joint Torque Proxies

This repository contains the source code for a treadmill motion-capture and sEMG workflow that reconstructs right-leg marker kinematics, builds subject-specific lower-limb torque proxy labels, and evaluates online causal prediction models for future joint torque proxies.

The repository is code-only. Raw videos, sEMG recordings, intermediate tracking masks, trained checkpoints, generated figures, and experiment result tables are not included.

## Pipeline

1. Video preprocessing and marker-mask tracking.
2. Dual-view marker center extraction and paired front/side fusion.
3. Approximate 3D right-leg reconstruction.
4. Subject-specific torque proxy generation from reconstructed kinematics.
5. Dense sEMG-kinematics alignment and baseline intent models.
6. Scientific evaluation of offline and online causal prediction models, including streaming validation, latency benchmarking, horizon tests, ablations, baselines, and seed stability.

## Repository Layout

- `01_video/`: video compression utilities.
- `02_sam2_masks/`: marker mask tracking and mask editing utilities.
- `03_merge_and_centers/`: tracking run merge, subset copy, and marker-center extraction.
- `04_right_leg_3d/`: dual-view origin selection, 3D right-leg fusion, gap filling, and preview generation.
- `05_emg_torque_intent_model/`: dense EMG-kinematics mapping and exploratory EMG-to-torque models.
- `06_sci_evaluation/`: SCI-facing offline and online causal prediction experiments.
- Root `right_leg_true3d_*.py`: 3D preprocessing, kinematics, and torque proxy generation scripts.

## Environment

Install the shared Python dependencies:

```bash
pip install -r requirements.txt
```

The training and online evaluation scripts use PyTorch. A CUDA-capable GPU is recommended for full experiments.

## Main Entry Points

Generate right-leg torque proxy data:

```bash
powershell -ExecutionPolicy Bypass -File run_right_leg_true3d_pipeline.ps1
```

Run the offline SCI experiment suite:

```bash
python 06_sci_evaluation/run_all_sci_experiments.py
```

Run the online causal SCI experiment suite:

```bash
python 06_sci_evaluation/run_online_sci_experiments.py --full
```

Run quick smoke checks:

```bash
python 06_sci_evaluation/run_online_sci_experiments.py --quick
```

## Data

The code expects local raw/intermediate data paths from the original experiment workspace. Before reproducing experiments, place the required videos, marker-center CSV files, EMG files, torque-proxy CSV files, and split/result directories in the paths expected by the scripts or update the path constants locally.
