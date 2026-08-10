# RF-TCN: Online-Causal Lower-Limb Torque-Proxy Forecasting

Official implementation and reproducibility materials for:

*Online-Causal Forecasting of Physics-Derived Lower-Limb Torque Proxies from Low-Cost Dual-View Motion Capture: A Subject-Specific Feasibility Study*

**Ange Tong**

This repository provides a strict online-causal, leakage-controlled, subject-specific feasibility framework for low-cost physics-derived torque-proxy forecasting. The final reported model is an RF-TCN evaluated for 100-ms-ahead prediction from a causal gait-context representation.

```mermaid
flowchart LR
    A[Dual-view video] --> B[Marker trajectories]
    B --> C[3D lower-limb reconstruction]
    C --> D[Physics-derived torque proxies]

    E[Motion / contact state] --> F[Online-causal gait context]
    F --> G[RF-TCN]
    G --> H[100-ms torque-proxy forecast]

    D --> I[Training / evaluation targets]
    I --> G
```

## Overview

The codebase implements an online-causal workflow for forecasting physics-derived lower-limb torque proxies from low-cost dual-view motion capture. It covers marker processing, train-only synchronization, approximate 3D reconstruction, torque-proxy generation, online-causal gait-context extraction, temporal forecasting, and streaming computational evaluation.

The current study is subject-specific and evaluates 100-ms-ahead prediction. The predicted quantities are physics-derived torque proxies, not externally measured biological joint moments.

## Highlights

- Online-causal 100-ms forecasting of lower-limb torque proxies.
- RF-TCN using a causal gait-context representation.
- Controlled K7/K9 receptive-field ablation.
- Five-seed training-stability analysis.
- 20-Hz streaming computational benchmark on CUDA.

## Main Results

Final RF-TCN five-seed strict-test performance:

| Metric | Five-seed mean ± SD |
| --- | ---: |
| MAE | 0.133802 ± 0.001061 |
| RMSE | 0.206227 ± 0.001090 |
| NRMSE | 0.129290 ± 0.000759 |
| R² | 0.444477 ± 0.005268 |
| Pearson r | 0.653824 ± 0.004230 |

Controlled kernel-only ablation:

| Model | Nominal receptive field | Parameters | Five-seed MAE |
| --- | ---: | ---: | ---: |
| K7 RF-TCN | 373 ms | 1,056,772 | 0.134970 |
| K9 RF-TCN | 497 ms | 1,353,220 | 0.133802 |

The mean five-seed MAE difference was K9 - K7 = -0.001168, with K9 lower in 3/5 seeds. For seed 2026, a paired 5-s moving-block bootstrap on the strict test windows gave a mean Delta MAE 95% CI of [-0.006157, +0.000147]. A controlled kernel-only ablation therefore showed a small average MAE advantage for the 497-ms receptive field across five seeds, but the advantage was not uniform across seeds and the seed-2026 paired interval for mean MAE included zero.

At seed 2026, the final RF-TCN package reduced 100-ms MAE by approximately 2.47% relative to the original causal-context reference. The paired 5-s moving-block bootstrap interval for Delta MAE was [-0.005028, -0.000723]. This is a package-level comparison rather than a kernel-only effect because the original reference differed in more than receptive-field size.

## Repository Structure

| Path | Purpose |
| --- | --- |
| `01_video/` | Video-derived marker-processing utilities and retained intermediate scripts. |
| `02_sam2_masks/` | Mask-related preprocessing utilities. |
| `03_merge_and_centers/` | Marker center extraction and merge utilities. |
| `04_right_leg_3d/` | Right-leg 3D reconstruction and related derived outputs. |
| `06_sci_evaluation/` | Final evaluation scripts, derived evaluation outputs, ablations, stability checks, and runtime benchmark outputs. |
| `06_sci_evaluation/paper_results_v3/` | Derived evaluation outputs used for manuscript tables, statistical analyses, and reproducibility checks. |
| `align_emg_to_kinematics.py` | Synchronization utility for EMG/kinematic alignment. |
| `export_cleaned_pcm.py` | PCM export helper used in the processing workflow. |
| `right_leg_true3d_*.py` | Torque-proxy generation and lower-limb dynamics utilities. |
| `run_right_leg_true3d_pipeline.ps1` | Windows PowerShell entry point for the right-leg 3D and torque-proxy pipeline. |
| `requirements.txt` | Python dependency list used by this codebase. |

## Reproducibility Scope

| Component | Availability |
| --- | --- |
| Source code | Public |
| Training/evaluation scripts | Public |
| Derived CSV/JSON results | Public |
| Five-seed stability results | Public |
| K7/K9 ablation results | Public |
| Alignment sensitivity results | Public |
| Runtime benchmark outputs | Public |
| Raw participant video | Not public - participant privacy |
| Raw sEMG recordings | Not public - participant privacy |
| Model checkpoints | Not included |
| Full rerun from raw recordings | Requires access to private source data |

## Installation

The tested development environment for the final benchmark was Windows 11, Python 3.13.5, PyTorch 2.9.0+cu130, CUDA 13.0, and an NVIDIA GeForce RTX 5060 Laptop GPU.

Install dependencies:

```bash
pip install -r requirements.txt
```

Use a CUDA-enabled PyTorch build when reproducing GPU training or CUDA runtime measurements.

## Quick Start / Reproduction

Prepare the private local source data according to the expected project layout, then run the processing and evaluation scripts in order.

1. Synchronize EMG and kinematics:

```bash
python align_emg_to_kinematics.py
```

The final frozen train-only alignment uses a 559-frame offset, corresponding to 9.317 s at the nominal kinematic frame rate. A local sensitivity analysis confirmed that the frozen 559-frame training-derived offset was a local maximum within the examined +/-30-frame neighborhood.

2. Generate right-leg 3D reconstruction and torque-proxy outputs:

```powershell
powershell -ExecutionPolicy Bypass -File run_right_leg_true3d_pipeline.ps1
```

3. Generate or verify the evaluation split manifest:

```bash
python 06_sci_evaluation/splits.py
```

4. Train and evaluate the final RF-TCN five-seed package:

```bash
python 06_sci_evaluation/rf_tcn_seed_stability/scripts/run_rf_tcn_seed_stability.py --device cuda --force
```

The optional `RF_TCN_SOURCE_C1_DIR` environment variable can point to an existing final seed-2026 RF-TCN checkpoint directory for reuse where supported by the scripts.

5. Run final consistency checks and paper-table export helpers:

```bash
python 06_sci_evaluation/final_q2_checks.py
```

6. Run the final online streaming computational benchmark:

```bash
python 06_sci_evaluation/run_rf_tcn_runtime_final.py
```

The optional `RF_TCN_CHECKPOINT` environment variable can be used to provide an explicit final checkpoint path for the runtime benchmark.

## Runtime Benchmark

The final benchmark measured the online streaming computational path with a 50-ms update deadline and 6,069 timed steady-state updates.

| Device | Complete update median | Complete update p95 | Complete update p99 | Complete update max | Misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 33.838 ms | 67.148 ms | 71.370 ms | 105.625 ms | 1,658 / 6,069 (27.319%) |
| CUDA | 19.321 ms | 21.778 ms | 25.030 ms | 34.774 ms | 0 / 6,069 (0.000%) |

CUDA model-inference-only timing was 1.468 ms median, 2.511 ms p95, 2.982 ms p99, and 5.264 ms max. The CUDA configuration supported the 20-Hz computational update budget in this replay benchmark, with no steady-state deadline misses.

This benchmark evaluates the online streaming computational path from marker-coordinate / PCM inputs to prediction. It does not include camera capture, marker detection/tracking, or full dual-view reconstruction latency, and it should not be interpreted as hard-real-time certification, sensor-to-actuator latency, or safety-critical validation.

## Data Availability

Raw participant videos and raw sEMG recordings are not distributed because they contain participant-related experimental data and may raise privacy/consent concerns. The repository provides source code and selected derived CSV/JSON outputs for inspection of the reported workflow and results.

Full end-to-end reproduction from raw recordings requires access to the private experimental source files.

## Limitations

- This is an N = 1 subject-specific feasibility study.
- Evaluation is within-session, not multi-subject or cross-session validation.
- No external force-plate or validated inverse-dynamics reference is provided.
- Physics-derived torque proxies are not biological ground-truth moments.
- Motion-derived context inputs and motion-derived torque-proxy targets share source dependencies.
- The runtime benchmark does not include the full camera perception pipeline.

## Citation

If you use this repository, code, or derived results in academic work, please cite the associated manuscript.

```bibtex
@article{tong2026onlinecausal,
  title={Online-Causal Forecasting of Physics-Derived Lower-Limb Torque Proxies from Low-Cost Dual-View Motion Capture: A Subject-Specific Feasibility Study},
  author={Tong, Ange},
  year={2026},
  note={arXiv preprint, identifier pending}
}
```

## License

This repository is released under the MIT License. See `LICENSE` for details.

## Contact

Ange Tong

Email: 2024140315@stu.hit.edu.cn

GitHub: https://github.com/Alfred-Duncan
