from __future__ import annotations

import json

import pandas as pd

from sci_common import RESULTS_DIR, SPLITS_DIR, ensure_dirs


def table(path, cols: list[str] | None = None, where=None) -> str:
    p = RESULTS_DIR / path if not str(path).startswith(str(SPLITS_DIR)) else path
    if not p.exists():
        return "_Not generated yet._"
    df = pd.read_csv(p, encoding="utf-8-sig")
    if where is not None:
        df = where(df)
    if cols:
        cols = [c for c in cols if c in df.columns]
        df = df[cols]
    return df.head(80).to_markdown(index=False) if not df.empty else "_No rows._"


def main() -> None:
    ensure_dirs()
    audit = json.loads((RESULTS_DIR / "dataset_audit.json").read_text(encoding="utf-8"))
    causal = json.loads((RESULTS_DIR / "causal_phase_validation.json").read_text(encoding="utf-8")) if (RESULTS_DIR / "causal_phase_validation.json").exists() else {}
    contact = json.loads((RESULTS_DIR / "causal_contact_validation.json").read_text(encoding="utf-8")) if (RESULTS_DIR / "causal_contact_validation.json").exists() else {}
    feature_lineage = json.loads((RESULTS_DIR / "feature_causality_manifest.json").read_text(encoding="utf-8")) if (RESULTS_DIR / "feature_causality_manifest.json").exists() else {}
    split_map = pd.read_csv(SPLITS_DIR / "split_sample_map.csv", encoding="utf-8-sig")
    split_feas = pd.read_csv(SPLITS_DIR / "split_feasibility.csv", encoding="utf-8-sig") if (SPLITS_DIR / "split_feasibility.csv").exists() else pd.DataFrame()
    split_dur = (split_map["split"].value_counts() / 1000.0).to_dict()
    windows_path = RESULTS_DIR / "proposed_tcn_h100_emg_causal_phase_seed2026" / "causal_windows.csv"
    windows = pd.read_csv(windows_path, encoding="utf-8-sig") if windows_path.exists() else pd.DataFrame()
    split_counts = windows["split"].value_counts().to_dict() if not windows.empty else {}

    lines = [
        "# SCI Results Summary",
        "",
        "This summary is generated from the strict SCI evaluation workflow. Quick-mode numbers are for protocol/runtime validation, not final paper claims.",
        "",
        "## Study Scope",
        "",
        "- Single participant.",
        "- Within-subject and within-session evaluation.",
        "- Uses existing cleaned EMG, contact/phase annotations, kinematics, and physics-derived joint torque proxy labels.",
        "- No force plate measurements.",
        "- No cross-subject validation.",
        "- The target is a physics-derived joint torque proxy / biomechanical torque proxy, not ground-truth torque.",
        "",
        "## Causal Prediction Protocol",
        "",
        "- Input window: `[t - 500 ms, t)`.",
        "- Target: `t + h`, where `h in {0, 50, 100, 150, 200} ms`.",
        "- Feature and torque scalers are fit only on train windows.",
        "- Test data are never used for early stopping or hyperparameter selection.",
        "",
        "## Causal Contact",
        "",
        "- Main contact features are generated from video-derived marker height, fixed thresholding, streaming causal debounce, and previous-frame zero-order hold.",
        "- Source marker columns: `C_Z_mm` for rear/hindfoot and `D_Z_mm` for forefoot.",
        f"- Rear threshold: `{contact.get('rear_threshold_m', 'unknown')}` m.",
        f"- Fore threshold: `{contact.get('fore_threshold_m', 'unknown')}` m.",
        f"- Debounce: rear on/off `{contact.get('rear_on_frames', 'unknown')}/{contact.get('rear_off_frames', 'unknown')}` frames; fore on/off `{contact.get('fore_on_frames', 'unknown')}/{contact.get('fore_off_frames', 'unknown')}` frames.",
        f"- 60 Hz to 1000 Hz resampling: `{contact.get('resampling_method', 'unknown')}`.",
        f"- Linear interpolation used: `{contact.get('linear_interpolation_used', 'unknown')}`.",
        f"- Backward time shift applied: `{contact.get('backward_time_shift_applied', 'unknown')}`.",
        f"- Contact detection latency: approximately `{contact.get('contact_detection_latency_ms', 'unknown')}` ms.",
        f"- Contact prefix invariance pass: `{contact.get('contact_prefix_invariance_pass', 'unknown')}` with `{contact.get('contact_prefix_failures', 'unknown')}` failures over `{contact.get('n_prefix_tests', 'unknown')}` tests.",
        "",
        "## Causal Phase",
        "",
        "- Main deployable feature set uses `emg_causal_phase`.",
        "- Causal gait phase is estimated online from `causal_stance_R` onset and elapsed stance time.",
        "- Expected stance duration uses only previously completed stance cycles, with a fixed default until history exists.",
        f"- Causal phase validation: `uses_future_samples={causal.get('uses_future_samples', 'unknown')}`.",
        f"- Completed cycles tracked: `{causal.get('total_completed_cycles_seen', 'unknown')}`.",
        f"- Fallback policy: `{causal.get('fallback_policy', 'unknown')}`.",
        f"- Phase prefix invariance pass: `{causal.get('prefix_invariance_pass', contact.get('phase_prefix_invariance_pass', 'unknown'))}`.",
        f"- Phase prefix max absolute difference: `{causal.get('max_absolute_difference', contact.get('phase_prefix_max_absolute_difference', 'unknown'))}`.",
        "",
        "## Oracle Phase",
        "",
        "- `stance_phase_R`, `stance_phase_sin`, and `stance_phase_cos` are treated as offline oracle upper-bound features only.",
        "- They are not used as the main SCI/deployable input.",
        "- Offline contact columns `stance_R`, `rear_contact_R`, and `fore_contact_R` are treated as offline/oracle references only.",
        "",
        "## Feature Causality",
        "",
        "| feature | causal | role/source |",
        "|:--|:--|:--|",
        *[
            f"| {name} | {info.get('causal', 'unknown')} | {info.get('role', info.get('source', ''))} |"
            for name, info in feature_lineage.items()
        ],
        "",
        "## Dataset And Motion Mapping",
        "",
        f"- Effective EMG duration: {audit['emg_duration_sec']:.3f} s.",
        f"- Effective overlap samples: {audit['effective_overlap_samples']}.",
        f"- Kinematics frames: {audit['kinematics_frames']}.",
        "",
        "### Fixed motion episode summary",
        "",
        table("phase_episode_summary.csv", ["coarse_phase", "duration_sec", "n_episodes", "n_samples"]),
        "",
        "### Legacy vs fixed mapping",
        "",
        table("phase_mapping_comparison.csv"),
        "",
        "## Split Summary",
        "",
        f"- Train duration: {split_dur.get('train', 0):.3f} s.",
        f"- Validation duration: {split_dur.get('val', 0):.3f} s.",
        f"- Test duration: {split_dur.get('test', 0):.3f} s.",
        f"- Purge duration: {split_dur.get('purge', 0):.3f} s.",
        f"- 100 ms causal windows: train={split_counts.get('train', 0)}, val={split_counts.get('val', 0)}, test={split_counts.get('test', 0)}.",
        "",
        "### Activity split and purge ownership",
        "",
        split_feas.to_markdown(index=False) if not split_feas.empty else "_Not generated yet._",
        "",
        "## Rare Activity Feasibility",
        "",
        table("rare_activity_split_notes.csv"),
        "",
        "## Quick 100 ms Input Ablation",
        "",
        table("input_ablation_results.csv", ["feature_set", "joint", "MAE", "RMSE", "R2", "Pearson_r"], lambda d: d[d["joint"] == "mean"]),
        "",
        "## Quick 100 ms Baselines",
        "",
        table("baseline_model_results.csv", ["model", "joint", "MAE", "RMSE", "R2", "Pearson_r"], lambda d: d[d["joint"] == "mean"]),
        "",
        "## Prediction Horizon",
        "",
        table("horizon_results.csv", ["horizon_ms", "joint", "MAE", "RMSE", "R2", "Pearson_r"], lambda d: d[d["joint"] == "mean"]),
        "",
        "## Confidence Intervals And Seeds",
        "",
        "Bootstrap CI:",
        "",
        table("bootstrap_confidence_intervals.csv", ["model", "horizon_ms", "feature_set", "joint", "metric", "estimate", "ci_lower", "ci_upper"]),
        "",
        "Seed stability:",
        "",
        table("seed_stability_results.csv", ["joint", "metric", "seed", "value", "mean", "std"], lambda d: d[d["joint"] == "mean"]),
        "",
        "## Full Run Scope",
        "",
        "- Proposed horizon: 5 trainings.",
        "- Input ablation: 8 trainings.",
        "- Baseline comparison: 7 trainings.",
        "- Five-seed stability: 5 trainings.",
        "- Total planned full trainings: 25. Some overlap with Proposed 100 ms can be reused if desired, but the runner executes explicit reproducible runs.",
    ]
    out = RESULTS_DIR / "SCI_RESULTS_SUMMARY.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved summary: {out}")


if __name__ == "__main__":
    main()
