from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sci_common import (
    COARSE_PHASES,
    DEFAULT_KINEMATICS_CSV,
    DEFAULT_PCM_DIR,
    DEFAULT_SEGMENT_CSV,
    DEFAULT_TORQUE_CSV,
    EMG_FS,
    FEATURE_LOOKBACK_MS,
    KIN_FPS,
    KIN_START_FRAME,
    OVERLAP_SAMPLES,
    RESULTS_DIR,
    STRIDE_MS,
    TORQUE_COLS,
    WINDOW_MS,
    build_sample_phase_labels,
    ensure_dirs,
    legacy_normalize_phase_name,
    load_pcm_channels,
    load_oracle_contact_conditions,
    load_oracle_phase_conditions,
    load_phase_conditions,
    load_segments,
    load_torque_proxy,
    write_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit existing EMG, kinematics, torque proxy, and phase annotation files.")
    parser.add_argument("--pcm-dir", type=Path, default=DEFAULT_PCM_DIR)
    parser.add_argument("--kinematics-csv", type=Path, default=DEFAULT_KINEMATICS_CSV)
    parser.add_argument("--torque-csv", type=Path, default=DEFAULT_TORQUE_CSV)
    parser.add_argument("--segment-csv", type=Path, default=DEFAULT_SEGMENT_CSV)
    args = parser.parse_args()

    ensure_dirs()
    raw, channel_names = load_pcm_channels(args.pcm_dir)
    kin = pd.read_csv(args.kinematics_csv, encoding="utf-8-sig")
    torque_df = pd.read_csv(args.torque_csv, encoding="utf-8-sig")
    segments = load_segments(args.segment_csv)
    sample_count = min(raw.shape[1], OVERLAP_SAMPLES, int(segments["end_sample"].max()) + 1)
    torque = load_torque_proxy(args.torque_csv, sample_count)
    phase_cond, phase_cond_names = load_phase_conditions(args.kinematics_csv, sample_count)
    oracle_cond, oracle_names = load_oracle_phase_conditions(args.torque_csv, sample_count)
    oracle_contact, oracle_contact_names = load_oracle_contact_conditions(args.torque_csv, sample_count)
    coarse_labels, fine_labels = build_sample_phase_labels(segments, sample_count)

    motion_manifest = segments.reset_index(drop=True).copy()
    motion_manifest.insert(0, "episode_id", np.arange(len(motion_manifest)))
    motion_manifest = motion_manifest[
        ["episode_id", "coarse_phase", "fine_phase", "start_sample", "end_sample", "start_sec", "end_sec", "duration_sec"]
    ]
    motion_manifest_path = RESULTS_DIR / "motion_episode_manifest.csv"
    motion_manifest.to_csv(motion_manifest_path, index=False, encoding="utf-8-sig")

    rows = []
    for phase in COARSE_PHASES:
        phase_rows = motion_manifest[motion_manifest["coarse_phase"] == phase]
        sample_mask = coarse_labels == phase
        rows.append(
            {
                "coarse_phase": phase,
                "duration_sec": float(sample_mask.sum() / EMG_FS),
                "n_samples": int(sample_mask.sum()),
                "n_episodes": int(len(phase_rows)),
                "first_start_sample": int(phase_rows["start_sample"].min()) if len(phase_rows) else None,
                "last_end_sample": int(phase_rows["end_sample"].max()) if len(phase_rows) else None,
            }
        )
    phase_summary = pd.DataFrame(rows)
    legacy_segments = segments.copy()
    legacy_segments["legacy_coarse_phase"] = legacy_segments["fine_phase"].map(legacy_normalize_phase_name)
    legacy_rows = []
    for phase in COARSE_PHASES:
        fixed_rows = motion_manifest[motion_manifest["coarse_phase"] == phase]
        old_rows = legacy_segments[legacy_segments["legacy_coarse_phase"] == phase]
        legacy_rows.append(
            {
                "coarse_phase": phase,
                "legacy_duration_sec": float(old_rows["duration_sec"].sum()) if len(old_rows) else 0.0,
                "legacy_n_episodes": int(len(old_rows)),
                "fixed_duration_sec": float(fixed_rows["duration_sec"].sum()) if len(fixed_rows) else 0.0,
                "fixed_n_episodes": int(len(fixed_rows)),
            }
        )
    mapping_comparison = pd.DataFrame(legacy_rows)

    torque_stats = []
    for i, col in enumerate(TORQUE_COLS):
        values = torque[:, i]
        torque_stats.append(
            {
                "signal": col,
                "min": float(np.nanmin(values)),
                "max": float(np.nanmax(values)),
                "mean": float(np.nanmean(values)),
                "std": float(np.nanstd(values)),
                "nan_count": int(np.isnan(values).sum()),
            }
        )
    torque_summary = pd.DataFrame(torque_stats)

    filled_cols = [c for c in kin.columns if c.endswith("_filled")]
    filled_total = int(kin[filled_cols].sum().sum()) if filled_cols else 0
    filled_possible = int(kin[filled_cols].size) if filled_cols else 0
    window_samples = int(round(WINDOW_MS / 1000 * EMG_FS))
    stride_samples = int(round(STRIDE_MS / 1000 * EMG_FS))
    lookback_samples = int(round(FEATURE_LOOKBACK_MS / 1000 * EMG_FS))
    max_horizon = 200
    max_horizon_samples = int(round(max_horizon / 1000 * EMG_FS))
    possible_windows = max(0, (sample_count - max_horizon_samples - window_samples - lookback_samples) // stride_samples + 1)

    audit = {
        "emg_duration_sec": float(sample_count / EMG_FS),
        "emg_total_file_samples_min": int(raw.shape[1]),
        "effective_overlap_samples": int(sample_count),
        "kinematics_frames": int(len(kin)),
        "emg_fs": EMG_FS,
        "kinematics_fps": KIN_FPS,
        "kin_start_frame": KIN_START_FRAME,
        "effective_sync_interval": {
            "emg_start_sample": 0,
            "emg_end_sample": int(sample_count - 1),
            "emg_start_sec": 0.0,
            "emg_end_sec": float((sample_count - 1) / EMG_FS),
            "kin_start_frame": KIN_START_FRAME,
            "kin_end_frame": float(KIN_START_FRAME + (sample_count - 1) * KIN_FPS / EMG_FS),
        },
        "emg_channel_names": channel_names,
        "coarse_phase_summary": rows,
        "torque_proxy_summary": torque_stats,
        "kinematics_nan_count": int(kin.isna().sum().sum()),
        "torque_csv_nan_count": int(torque_df.isna().sum().sum()),
        "filled_coordinate_count": filled_total,
        "filled_coordinate_possible": filled_possible,
        "filled_coordinate_ratio": float(filled_total / filled_possible) if filled_possible else 0.0,
        "phase_condition_ranges": {
            name: {"min": float(np.nanmin(phase_cond[:, i])), "max": float(np.nanmax(phase_cond[:, i]))}
            for i, name in enumerate(phase_cond_names)
        },
        "oracle_contact_condition_ranges": {
            name: {"min": float(np.nanmin(oracle_contact[:, i])), "max": float(np.nanmax(oracle_contact[:, i]))}
            for i, name in enumerate(oracle_contact_names)
        },
        "oracle_phase_condition_ranges": {
            name: {"min": float(np.nanmin(oracle_cond[:, i])), "max": float(np.nanmax(oracle_cond[:, i]))}
            for i, name in enumerate(oracle_names)
        },
        "possible_500ms_causal_windows_before_split": int(possible_windows),
        "required_coarse_phases_present": {
            phase: bool((phase_summary.loc[phase_summary["coarse_phase"] == phase, "n_episodes"].iloc[0] > 0))
            for phase in COARSE_PHASES
        },
    }
    write_json(RESULTS_DIR / "dataset_audit.json", audit)

    audit_rows = [
        {"section": "dataset", "item": "emg_duration_sec", "value": audit["emg_duration_sec"]},
        {"section": "dataset", "item": "effective_overlap_samples", "value": audit["effective_overlap_samples"]},
        {"section": "dataset", "item": "kinematics_frames", "value": audit["kinematics_frames"]},
        {"section": "dataset", "item": "emg_fs", "value": EMG_FS},
        {"section": "dataset", "item": "kinematics_fps", "value": KIN_FPS},
        {"section": "dataset", "item": "possible_500ms_causal_windows_before_split", "value": possible_windows},
    ]
    for row in rows:
        audit_rows.append({"section": "phase_duration_sec", "item": row["coarse_phase"], "value": row["duration_sec"]})
        audit_rows.append({"section": "phase_episode_count", "item": row["coarse_phase"], "value": row["n_episodes"]})
    for row in torque_stats:
        for key in ["min", "max", "mean", "std", "nan_count"]:
            audit_rows.append({"section": "torque_proxy", "item": f"{row['signal']}:{key}", "value": row[key]})
    pd.DataFrame(audit_rows).to_csv(RESULTS_DIR / "dataset_audit.csv", index=False, encoding="utf-8-sig")
    phase_summary.to_csv(RESULTS_DIR / "phase_episode_summary.csv", index=False, encoding="utf-8-sig")
    mapping_comparison.to_csv(RESULTS_DIR / "phase_mapping_comparison.csv", index=False, encoding="utf-8-sig")
    torque_summary.to_csv(RESULTS_DIR / "torque_proxy_summary.csv", index=False, encoding="utf-8-sig")
    print(f"Saved audit: {RESULTS_DIR / 'dataset_audit.json'}")
    print(f"Saved motion episodes: {motion_manifest_path}")


if __name__ == "__main__":
    main()
