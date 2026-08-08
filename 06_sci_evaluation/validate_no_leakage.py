from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sci_common import FEATURE_LOOKBACK_MS, RESULTS_DIR, SPLITS_DIR, EMG_FS, ensure_dirs, sha256_file, write_json, causal_phase_validation_report, feature_causality_manifest
from sci_dataset import build_bundle, windows_to_frame


def interval_set(windows: pd.DataFrame, start_col: str, end_col_exclusive: str) -> set[int]:
    samples: set[int] = set()
    for _, row in windows.iterrows():
        samples.update(range(int(row[start_col]), int(row[end_col_exclusive])))
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate causal windows and split manifests for temporal leakage.")
    parser.add_argument("--horizon-ms", type=int, default=100)
    parser.add_argument("--feature-set", default="emg_causal_phase")
    args = parser.parse_args()

    ensure_dirs()
    bundle = build_bundle(args.horizon_ms, feature_set=args.feature_set)
    win = windows_to_frame(bundle.windows)
    if win.empty:
        raise RuntimeError("No windows available.")

    failures: list[str] = []
    for _, row in win.iterrows():
        if int(row["target_sample"]) < int(row["input_end_sample"]):
            failures.append("prediction target is inside input window")
            break

    split_map = pd.read_csv(SPLITS_DIR / "split_sample_map.csv", encoding="utf-8-sig")
    split_arr = split_map["split"].to_numpy()
    lookback = int(round(FEATURE_LOOKBACK_MS / 1000 * EMG_FS))
    for _, row in win.iterrows():
        s = int(row["input_start_sample"])
        e = int(row["input_end_sample"])
        t = int(row["target_sample"])
        split = str(row["split"])
        support_start = max(0, s - lookback + 1)
        if not np.all(split_arr[s:e] == split):
            failures.append("input window crosses split boundary")
            break
        if split_arr[t] != split:
            failures.append("target sample crosses split boundary")
            break
        if not np.all(split_arr[support_start:e] == split):
            failures.append("causal feature support crosses split or purge boundary")
            break

    train = win[win["split"] == "train"]
    val = win[win["split"] == "val"]
    test = win[win["split"] == "test"]
    train_inputs = interval_set(train, "input_start_sample", "input_end_sample")
    val_inputs = interval_set(val, "input_start_sample", "input_end_sample")
    test_inputs = interval_set(test, "input_start_sample", "input_end_sample")
    train_targets = set(int(x) for x in train["target_sample"].tolist())
    val_targets = set(int(x) for x in val["target_sample"].tolist())
    test_targets = set(int(x) for x in test["target_sample"].tolist())

    if train_inputs & test_inputs:
        failures.append("train input samples overlap test input samples")
    if train_inputs & val_inputs:
        failures.append("train input samples overlap validation input samples")
    if val_inputs & test_inputs:
        failures.append("validation input samples overlap test input samples")
    if train_targets & test_inputs:
        failures.append("train target samples overlap test input samples")
    if test_targets & train_inputs:
        failures.append("test target samples overlap train input samples")
    if val_targets & test_inputs:
        failures.append("validation target samples overlap test input samples")

    split_manifest = SPLITS_DIR / "split_manifest.csv"
    causal_phase_report = causal_phase_validation_report(sample_count=bundle.features.shape[1])
    phase_validation_path = RESULTS_DIR / "causal_phase_validation.json"
    if phase_validation_path.exists():
        import json

        previous_phase_report = json.loads(phase_validation_path.read_text(encoding="utf-8"))
        for key in ["prefix_invariance_pass", "max_absolute_difference", "phase_prefix_failures"]:
            if key in previous_phase_report:
                causal_phase_report[key] = previous_phase_report[key]
    write_json(phase_validation_path, causal_phase_report)
    if causal_phase_report.get("uses_future_samples", True):
        failures.append("causal phase estimator reports future sample usage")
    manifest = feature_causality_manifest()
    write_json(RESULTS_DIR / "feature_causality_manifest.json", manifest)
    feature_info = manifest.get(args.feature_set, {})
    if args.feature_set == "emg_causal_phase" and not feature_info.get("causal", False):
        failures.append("main emg_causal_phase feature set is not fully causal")
    if args.feature_set not in {"oracle_phase_only", "emg_oracle_phase"} and feature_info.get("causal") is False:
        failures.append(f"non-oracle feature set {args.feature_set} is marked non-causal")
    contact_validation_path = RESULTS_DIR / "causal_contact_validation.json"
    if contact_validation_path.exists():
        import json

        contact_report = json.loads(contact_validation_path.read_text(encoding="utf-8"))
        if not contact_report.get("contact_prefix_invariance_pass", False):
            failures.append("causal contact prefix invariance failed")
        if not contact_report.get("phase_prefix_invariance_pass", False):
            failures.append("causal phase prefix invariance failed")
        if contact_report.get("linear_interpolation_used", True):
            failures.append("causal contact reports linear interpolation")
        if contact_report.get("backward_time_shift_applied", True):
            failures.append("causal contact reports backward time shift")
    else:
        failures.append("causal_contact_validation.json is missing")
    report = {
        "horizon_ms": args.horizon_ms,
        "feature_set": args.feature_set,
        "n_windows": int(len(win)),
        "window_counts": {k: int((win["split"] == k).sum()) for k in ["train", "val", "test"]},
        "split_manifest_hash": sha256_file(split_manifest),
        "normalization_policy": "feature and torque scalers are fit only from train windows in sci_dataset._fit_scalers",
        "test_used_for_early_stopping": False,
        "causal_phase_validation": causal_phase_report,
        "feature_causality": feature_info,
        "causal_contact_validation_path": str(contact_validation_path),
        "main_feature_uses_oracle": args.feature_set in {"oracle_phase_only", "emg_oracle_phase"},
        "failures": failures,
    }
    write_json(RESULTS_DIR / "leakage_validation.json", report)
    if failures:
        raise RuntimeError("TEMPORAL LEAKAGE VALIDATION FAILED: " + "; ".join(failures))
    print("NO TEMPORAL LEAKAGE DETECTED")


if __name__ == "__main__":
    main()
