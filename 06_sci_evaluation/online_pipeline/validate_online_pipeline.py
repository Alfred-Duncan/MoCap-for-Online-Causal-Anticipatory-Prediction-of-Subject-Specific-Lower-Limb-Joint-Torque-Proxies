from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sci_common import EMG_FS, KIN_FPS, KIN_START_FRAME, RESULTS_ONLINE_DIR, causal_features, ensure_dirs, load_pcm_channels, write_json
from online_pipeline.online_emg import clean_emg_streaming, load_online_cleaned_emg, load_raw_pcm_channels
from online_pipeline.online_marker_contact import causal_marker_hold, load_online_contact_conditions
from online_pipeline.online_phase import online_phase_conditions
from online_pipeline.streaming_replay import replay_online_stream


def maxdiff(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 and b.size == 0:
        return 0.0
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Online-Causal source, prefix, and stateful streaming features.")
    parser.add_argument("--sample-count", type=int, default=12000)
    parser.add_argument("--n-prefix-tests", type=int, default=8)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args()

    ensure_dirs()
    raw, names, raw_meta = load_raw_pcm_channels()
    n = min(args.sample_count, raw.shape[1])
    online_emg, _, emg_meta = load_online_cleaned_emg(sample_count=n)
    offline_emg, offline_names = load_pcm_channels()
    offline_emg = offline_emg[:, : min(n, offline_emg.shape[1])]
    raw_cmp = raw[:, : offline_emg.shape[1]]
    online_cmp = online_emg[:, : offline_emg.shape[1]]
    pcm_difference = {
        "raw_pcm_source": "电信号/*.pcm",
        "offline_cleaned_source": "电信号/cleaned_pcm_export/*.pcm",
        "same_channel_order": names == offline_names,
        "samples_compared": int(offline_emg.shape[1]),
        "raw_vs_offline_cleaned_mean_abs_difference": float(np.mean(np.abs(raw_cmp - offline_emg))),
        "online_cleaned_vs_offline_cleaned_mean_abs_difference": float(np.mean(np.abs(online_cmp - offline_emg))),
        "interpretation": "Offline-Reference uses retrospective cleaned PCM; Online-Causal starts from original PCM and only applies one-sided cleaning.",
    }

    _, _, _, marker_meta = causal_marker_hold(n_frames=max(20, int(n * KIN_FPS / EMG_FS) + KIN_START_FRAME + 1))
    contact, contact_names, contact_meta = load_online_contact_conditions(sample_count=n)
    phase_cond, phase_names, phase_meta = online_phase_conditions(contact)
    emg_features, feature_names = causal_features(online_emg, names, include_raw=True, include_engineered=True)
    engineered = emg_features[online_emg.shape[0] :, :]
    full_features = np.concatenate([emg_features, phase_cond.T.astype(np.float32)], axis=0)

    prefix_failures = []
    for end in np.linspace(max(1000, n // 8), n, args.n_prefix_tests, dtype=int):
        clean_prefix, _, _, _ = clean_emg_streaming(raw[:, :end])
        if maxdiff(online_emg[:, :end], clean_prefix) > args.tolerance:
            prefix_failures.append({"component": "online_emg_cleaning", "prefix": int(end)})
        n_frames = int(np.floor(KIN_START_FRAME + (end - 1) * KIN_FPS / EMG_FS)) + 1
        contact_prefix, _, _ = load_online_contact_conditions(sample_count=int(end), n_frames=n_frames)
        if maxdiff(contact[:end], contact_prefix) > args.tolerance:
            prefix_failures.append({"component": "marker_contact", "prefix": int(end)})
        phase_prefix, _, _ = online_phase_conditions(contact_prefix)
        if maxdiff(phase_cond[:end], phase_prefix) > args.tolerance:
            prefix_failures.append({"component": "phase", "prefix": int(end)})
        f_prefix, _ = causal_features(clean_prefix, names, include_raw=True, include_engineered=True)
        fp = np.concatenate([f_prefix, phase_prefix.T.astype(np.float32)], axis=0)
        if maxdiff(full_features[:, :end], fp) > args.tolerance:
            prefix_failures.append({"component": "features", "prefix": int(end)})

    replay = replay_online_stream(sample_count=n)
    cleaned_diff = maxdiff(online_emg, replay.emg_clean)
    engineered_diff = maxdiff(engineered, replay.engineered_emg)
    contact_diff = maxdiff(contact, replay.phase_conditions[:, :3])
    phase_diff = maxdiff(phase_cond, replay.phase_conditions)
    full_feature_diff = maxdiff(full_features, replay.features)
    model_input_diff = maxdiff(
        np.asarray([full_features[:, anchor - 500 : anchor] for anchor in replay.anchor_samples], dtype=np.float32),
        replay.model_inputs,
    )
    feature_equivalence = {
        "implementation": "Batch-Causal Reference vs Streaming-Causal Implementation",
        "tolerance": args.tolerance,
        "cleaned_emg_match": cleaned_diff <= args.tolerance,
        "engineered_emg_match": engineered_diff <= args.tolerance,
        "contact_match": contact_diff <= args.tolerance,
        "phase_match": phase_diff <= args.tolerance,
        "full_feature_match": full_feature_diff <= args.tolerance,
        "model_input_match": model_input_diff <= args.tolerance,
        "cleaned_emg_max_abs_difference": cleaned_diff,
        "engineered_emg_max_abs_difference": engineered_diff,
        "contact_max_abs_difference": contact_diff,
        "phase_max_abs_difference": phase_diff,
        "full_feature_max_abs_difference": full_feature_diff,
        "model_input_max_abs_difference": model_input_diff,
        "online_compatible": all(
            [
                cleaned_diff <= args.tolerance,
                engineered_diff <= args.tolerance,
                contact_diff <= args.tolerance,
                phase_diff <= args.tolerance,
                full_feature_diff <= args.tolerance,
                model_input_diff <= args.tolerance,
            ]
        ),
    }

    prefix_report = {
        "pipeline": "Online-Causal",
        "raw_pcm_loaded": True,
        "unfilled_marker_loaded": True,
        "online_emg_cleaner_runs": True,
        "marker_causal_hold_runs": True,
        "contact_causal": True,
        "phase_causal": True,
        "n_prefix_tests": args.n_prefix_tests,
        "prefix_invariance_pass": len(prefix_failures) == 0,
        "prefix_failures": prefix_failures,
        "emg_prefix_invariance": not any(f["component"] == "online_emg_cleaning" for f in prefix_failures),
        "marker_contact_prefix_invariance": not any(f["component"] == "marker_contact" for f in prefix_failures),
        "phase_prefix_invariance": not any(f["component"] == "phase" for f in prefix_failures),
        "feature_prefix_invariance": not any(f["component"] == "features" for f in prefix_failures),
    }
    validation = {
        "raw_pcm": raw_meta,
        "raw_vs_offline_cleaned_pcm": pcm_difference,
        "online_emg": emg_meta,
        "marker": marker_meta,
        "contact": contact_meta,
        "phase": phase_meta,
        "contact_names": contact_names,
        "phase_names": phase_names,
        "feature_count": len(feature_names) + len(phase_names),
        "prefix_validation": prefix_report,
        "streaming_feature_equivalence": feature_equivalence,
    }
    write_json(RESULTS_ONLINE_DIR / "online_prefix_validation.json", prefix_report)
    write_json(RESULTS_ONLINE_DIR / "streaming_feature_equivalence.json", feature_equivalence)
    write_json(RESULTS_ONLINE_DIR / "streaming_equivalence_validation.json", feature_equivalence)
    write_json(RESULTS_ONLINE_DIR / "online_pipeline_validation.json", validation)
    if not prefix_report["prefix_invariance_pass"] or not feature_equivalence["online_compatible"]:
        raise RuntimeError("Online-Causal validation failed")
    print("ONLINE PIPELINE VALIDATION PASSED")


if __name__ == "__main__":
    main()

