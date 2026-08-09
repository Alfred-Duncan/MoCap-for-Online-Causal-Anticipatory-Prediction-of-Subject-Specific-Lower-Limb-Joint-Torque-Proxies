# MoCap RF-TCN Torque Proxy Prediction

This repository is the compact code release for the final subject-specific lower-limb torque-proxy prediction workflow. It keeps the reproducible source code and selected derived CSV/JSON results for the final reported model, while excluding private raw videos, raw sEMG files, large intermediate caches, and model checkpoints.

## Scope

Kept in the main tree:

- video marker processing, synchronization, online-causal contact/phase feature generation
- right-leg 3D reconstruction and torque-proxy generation code
- final RF-TCN training/evaluation code
- K7 vs K9 controlled receptive-field ablation
- five-seed RF-TCN stability results
- train-only alignment local sensitivity results
- final online streaming computational runtime benchmark
- paper table/result export scripts and selected derived CSV/JSON outputs

Not kept:

- raw participant videos and raw sEMG recordings
- trained `.pt` checkpoints
- historical exploratory architecture folders such as CPST, PAM-TCN, JH-CMRF, and RF-GTCN
- presentation files and long method notes

## Repository Layout

- `01_video/`, `02_sam2_masks/`, `03_merge_and_centers/`, `04_right_leg_3d/`: marker extraction, merging, and 3D reconstruction utilities.
- `align_emg_to_kinematics.py`: video-sEMG alignment utilities.
- `right_leg_true3d_*.py`: torque-proxy generation from reconstructed 3D marker trajectories.
- `06_sci_evaluation/online_pipeline/`: online-causal raw/stateful feature processing.
- `06_sci_evaluation/train.py`, `06_sci_evaluation/sci_dataset.py`, `06_sci_evaluation/metrics.py`: core SCI training/evaluation code.
- `06_sci_evaluation/rf_tcn_seed_stability/`: final RF-TCN five-seed stability scripts and CSV/JSON outputs.
- `06_sci_evaluation/rf_tcn_kernel_ablation/`: controlled K7 vs K9 ablation outputs.
- `06_sci_evaluation/alignment_sensitivity/`: train-only local synchronization sensitivity CSV.
- `06_sci_evaluation/rf_tcn_runtime_final/`: final online streaming computational benchmark outputs.
- `06_sci_evaluation/paper_results_v3/`: selected derived tables, bootstrap statistics, method config, and audit JSON/CSV.

## Run Order

Install dependencies:

```bash
pip install -r requirements.txt
```

Prepare local private data outside Git, then run the processing stages as needed:

```bash
python align_emg_to_kinematics.py
powershell -ExecutionPolicy Bypass -File run_right_leg_true3d_pipeline.ps1
python 06_sci_evaluation/splits.py
```

Run the final RF-TCN five-seed stability study:

```bash
python 06_sci_evaluation/rf_tcn_seed_stability/scripts/run_rf_tcn_seed_stability.py --device cuda --force
```

`--force` is recommended for a clean clone because checkpoints are intentionally not stored in Git. If a local seed-2026 C1/RF-TCN checkpoint is available, set `RF_TCN_SOURCE_C1_DIR` to its directory and omit `--force` to reuse it.

Run the final K7 vs K9 and alignment checks:

```bash
python 06_sci_evaluation/final_q2_checks.py
```

Run the final online streaming computational benchmark:

```bash
python 06_sci_evaluation/run_rf_tcn_runtime_final.py
```

If the final seed-2026 checkpoint is stored outside the default path, set:

```bash
set RF_TCN_CHECKPOINT=path\to\best_model.pt
```

## Key Derived Results

- Final five-seed RF-TCN mean MAE: `0.133802`
- K7 mean MAE: `0.134970`
- K9 mean MAE: `0.133802`
- K9 minus K7 MAE: `-0.001168`
- K9 better seeds: `3/5`
- K7 vs K9 seed-2026 paired 5-s block bootstrap Delta MAE 95% CI: `[-0.006157, 0.000147]`
- Final CUDA complete-update p95: `21.778343 ms`
- Final CUDA complete-update p99: `25.030027 ms`
- Final CUDA deadline miss percentage: `0.000000%`
- Alignment local stability: `STABLE_LOCAL_MAXIMUM`

These are online streaming computational benchmark numbers, not hard real-time certification and not sensor-to-actuator latency.

## Data Availability

Raw participant video, raw sEMG, and model checkpoints are not included because they may contain private participant information and large binary artifacts. The repository contains source code and derived CSV/JSON outputs needed to inspect the final workflow. Full reruns require local access to the private experimental files with the same directory conventions or environment-variable overrides.
