from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from sci_common import (
    CONTACT_DEBOUNCE_OFF_FRAMES,
    CONTACT_DEBOUNCE_ON_FRAMES,
    CONTACT_FORE_Z_M,
    CONTACT_REAR_Z_M,
    DEFAULT_KINEMATICS_CSV,
    EMG_FS,
    KIN_FPS,
    KIN_START_FRAME,
    OVERLAP_SAMPLES,
    RESULTS_DIR,
    causal_stance_phase_from_contacts,
    causal_zero_order_hold,
    ensure_dirs,
    feature_causality_manifest,
    load_causal_contact_frames,
    load_pcm_channels,
    load_segments,
    write_json,
)


def prefix_sample_count(n_frames: int, sample_count: int) -> int:
    samples = np.arange(sample_count, dtype=np.float32)
    frame_at_sample = np.floor(samples * (KIN_FPS / EMG_FS) + KIN_START_FRAME).astype(int)
    valid = np.flatnonzero(frame_at_sample < n_frames)
    return int(valid[-1] + 1) if len(valid) else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate causal contact and causal phase source chain.")
    parser.add_argument("--n-prefix-tests", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    ensure_dirs()
    raw, _ = load_pcm_channels()
    segments = load_segments()
    sample_count = min(raw.shape[1], OVERLAP_SAMPLES, int(segments["end_sample"].max()) + 1)
    kin = pd.read_csv(DEFAULT_KINEMATICS_CSV, encoding="utf-8-sig", usecols=["C_Z_mm", "D_Z_mm"])
    full_frames, names, contact_meta = load_causal_contact_frames(DEFAULT_KINEMATICS_CSV)
    full_samples = causal_zero_order_hold(full_frames, sample_count)
    full_phase, phase_meta = causal_stance_phase_from_contacts(full_samples[:, 0])

    rng = np.random.default_rng(args.seed)
    min_frame = max(10, KIN_START_FRAME + int(2 * KIN_FPS))
    max_frame = min(len(kin), int(np.floor(KIN_START_FRAME + (sample_count - 1) * KIN_FPS / EMG_FS)))
    test_frames = sorted(set(rng.integers(min_frame, max_frame, size=args.n_prefix_tests).tolist() + [min_frame, max_frame]))

    contact_failures = 0
    phase_failures = 0
    max_phase_abs_diff = 0.0
    for n_frames in test_frames:
        prefix_frames, _, _ = load_causal_contact_frames(DEFAULT_KINEMATICS_CSV, n_frames=n_frames)
        if not np.array_equal(full_frames[:n_frames], prefix_frames):
            contact_failures += 1
        n_samples = prefix_sample_count(n_frames, sample_count)
        if n_samples <= 0:
            continue
        prefix_samples = causal_zero_order_hold(prefix_frames, n_samples)
        if not np.array_equal(full_samples[:n_samples], prefix_samples):
            contact_failures += 1
        prefix_phase, _ = causal_stance_phase_from_contacts(prefix_samples[:, 0])
        diff = float(np.max(np.abs(full_phase[:n_samples] - prefix_phase))) if n_samples else 0.0
        max_phase_abs_diff = max(max_phase_abs_diff, diff)
        if diff > 1e-6:
            phase_failures += 1

    manifest = feature_causality_manifest()
    main_sets = ["raw_emg", "engineered_emg", "contact_only", "causal_phase_only", "emg_contact", "emg_causal_phase"]
    main_feature_failures = [name for name in main_sets if not manifest[name]["causal"]]
    write_json(RESULTS_DIR / "feature_causality_manifest.json", manifest)
    write_json(RESULTS_DIR / "causal_phase_validation.json", {**phase_meta, "prefix_invariance_pass": phase_failures == 0, "max_absolute_difference": max_phase_abs_diff})
    report = {
        **contact_meta,
        "resampling_method": "previous-frame zero-order hold",
        "linear_interpolation_used": False,
        "n_prefix_tests": len(test_frames),
        "contact_prefix_invariance_pass": contact_failures == 0,
        "contact_prefix_failures": contact_failures,
        "phase_prefix_invariance_pass": phase_failures == 0,
        "phase_prefix_failures": phase_failures,
        "phase_prefix_max_absolute_difference": max_phase_abs_diff,
        "feature_causality_manifest": str(RESULTS_DIR / "feature_causality_manifest.json"),
        "main_feature_failures": main_feature_failures,
        "contact_detection_latency_ms": 1000.0 * max(CONTACT_DEBOUNCE_ON_FRAMES, CONTACT_DEBOUNCE_OFF_FRAMES) / KIN_FPS,
        "threshold_source": "right_leg_true3d_common.py CONTACT_REAR_Z_M / CONTACT_FORE_Z_M",
        "rear_threshold_m": CONTACT_REAR_Z_M,
        "fore_threshold_m": CONTACT_FORE_Z_M,
    }
    write_json(RESULTS_DIR / "causal_contact_validation.json", report)
    failures = []
    if contact_failures:
        failures.append(f"contact prefix invariance failures={contact_failures}")
    if phase_failures:
        failures.append(f"phase prefix invariance failures={phase_failures}")
    if main_feature_failures:
        failures.append("main feature sets marked non-causal: " + ",".join(main_feature_failures))
    if failures:
        raise RuntimeError("; ".join(failures))
    print("CAUSAL CONTACT VALIDATION PASSED")


if __name__ == "__main__":
    main()
