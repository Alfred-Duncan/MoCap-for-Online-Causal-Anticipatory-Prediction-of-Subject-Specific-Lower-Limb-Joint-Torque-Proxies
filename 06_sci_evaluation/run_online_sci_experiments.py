from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from sci_common import RESULTS_ONLINE_DIR, git_commit_hash


ROOT = Path(__file__).resolve().parent
RESULTS_ONLINE = RESULTS_ONLINE_DIR
MAIN_SEED = 2026
FULL_SEEDS = [2024, 2025, 2026, 2027, 2028]
INPUT_SETS = ["engineered_emg", "contact_only", "causal_phase_only", "emg_contact", "emg_causal_phase"]
BASELINES = ["ridge", "mlp", "lstm", "gru", "tcn", "transformer", "proposed_tcn"]
HORIZONS = [0, 50, 100, 150, 200]


def run(cmd: list[str]) -> None:
    print("RUN", " ".join(str(x) for x in cmd))
    subprocess.run(cmd, check=True, cwd=ROOT.parent)


def train_cmd(py: str, model: str, horizon: int, feature_set: str, quick: bool, seed: int = 2026) -> list[str]:
    cmd = [
        py,
        str(ROOT / "train.py"),
        "--pipeline",
        "online",
        "--model",
        model,
        "--horizon-ms",
        str(horizon),
        "--feature-set",
        feature_set,
        "--seed",
        str(seed),
    ]
    if quick:
        cmd.append("--quick")
    return cmd


def load_config(run_dir: Path) -> dict[str, object] | None:
    cfg_path = run_dir / "config.json"
    if not cfg_path.exists():
        return None
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def run_is_reusable(
    run_dir: Path,
    *,
    model: str,
    horizon: int,
    feature_set: str,
    seed: int,
    quick: bool,
    pipeline: str = "online_causal",
) -> tuple[bool, str]:
    if not (run_dir / "test_torque_metrics.csv").exists():
        return False, "missing test_torque_metrics.csv"
    cfg = load_config(run_dir)
    if cfg is None:
        return False, "missing config.json"
    expected = {
        "model": model,
        "horizon_ms": horizon,
        "feature_set": feature_set,
        "seed": seed,
    }
    for key, value in expected.items():
        if cfg.get(key) != value:
            return False, f"{key} mismatch: {cfg.get(key)} != {value}"
    if pipeline and cfg.get("pipeline", pipeline) != pipeline:
        return False, f"pipeline mismatch: {cfg.get('pipeline')} != {pipeline}"
    if not quick and cfg.get("quick") is True:
        return False, "full run cannot reuse quick=true result"
    return True, "compatible"


def run_train(py: str, model: str, horizon: int, feature_set: str, quick: bool, seed: int = 2026, force: bool = False) -> None:
    run_dir = RESULTS_ONLINE / f"{model}_h{horizon}_{feature_set}_seed{seed}"
    reusable, reason = run_is_reusable(run_dir, model=model, horizon=horizon, feature_set=feature_set, seed=seed, quick=quick)
    if reusable and not force:
        print(f"SKIP existing online run: {run_dir.name}")
        return
    if run_dir.exists() and (force or (not quick and "quick=true" in reason)):
        print(f"REMOVE stale online run: {run_dir.name} ({reason})")
        shutil.rmtree(run_dir)
    elif run_dir.exists() and not reusable:
        print(f"RETRAIN incompatible online run: {run_dir.name} ({reason})")
        shutil.rmtree(run_dir)
    run(train_cmd(py, model, horizon, feature_set, quick, seed=seed))


def write_alignment_report() -> None:
    RESULTS_ONLINE.mkdir(parents=True, exist_ok=True)
    payload = {
        "alignment_scope": "global offline pre-session calibration using the existing full-recording alignment workflow",
        "estimated_offset_samples": 8217,
        "estimated_offset_sec": 8.217,
        "estimated_video_frame_offset": 493,
        "prediction_test_metrics_used_for_alignment": False,
        "strict_train_only_alignment": False,
        "strict_train_only_alignment_status": "not performed",
        "hardware_synchronization_available": False,
        "online_runtime_policy": "offset is fixed before streaming replay and is not tuned during validation/test inference",
        "limitation": "Current dataset lacks hardware synchronization; this is real-time-compatible replay, not automatic online sync validation.",
    }
    override = os.environ.get("SCI_ALIGNMENT_REPORT_JSON")
    if override:
        override_path = Path(override)
        if not override_path.exists():
            raise FileNotFoundError(f"SCI_ALIGNMENT_REPORT_JSON does not exist: {override_path}")
        payload.update(json.loads(override_path.read_text(encoding="utf-8")))
    (RESULTS_ONLINE / "alignment_calibration_report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def collect_configs() -> pd.DataFrame:
    rows = []
    for path in RESULTS_ONLINE.iterdir():
        cfg = path / "config.json"
        if not cfg.exists():
            continue
        payload = json.loads(cfg.read_text(encoding="utf-8"))
        rows.append(
            {
                "run_dir": path.name,
                "model": payload.get("model"),
                "horizon_ms": payload.get("horizon_ms"),
                "feature_set": payload.get("feature_set"),
                "seed": payload.get("seed"),
                "pipeline": payload.get("pipeline"),
            }
        )
    return pd.DataFrame(rows)


def collect_csv(configs: pd.DataFrame, filename: str) -> pd.DataFrame:
    rows = []
    for _, cfg in configs.iterrows():
        path = RESULTS_ONLINE / cfg["run_dir"] / filename
        if not path.exists():
            continue
        df = pd.read_csv(path, encoding="utf-8-sig")
        for col in ["run_dir", "model", "horizon_ms", "feature_set", "seed", "pipeline"]:
            if col not in df.columns:
                df.insert(0, col, cfg[col])
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def aggregate_online() -> None:
    configs = collect_configs()
    if configs.empty:
        raise RuntimeError("No online run config.json files found.")
    all_metrics = collect_csv(configs, "test_torque_metrics.csv")
    all_metrics.to_csv(RESULTS_ONLINE / "online_all_test_torque_metrics.csv", index=False, encoding="utf-8-sig")
    horizon = all_metrics[
        (all_metrics["model"] == "proposed_tcn")
        & (all_metrics["feature_set"] == "emg_causal_phase")
        & (all_metrics["seed"] == MAIN_SEED)
    ].copy()
    horizon.to_csv(RESULTS_ONLINE / "online_horizon_results.csv", index=False, encoding="utf-8-sig")
    ablation_order = ["engineered_emg", "contact_only", "causal_phase_only", "emg_contact", "emg_causal_phase"]
    ablation = all_metrics[
        (all_metrics["model"] == "proposed_tcn")
        & (all_metrics["horizon_ms"] == 100)
        & (all_metrics["seed"] == MAIN_SEED)
        & (all_metrics["feature_set"].isin(ablation_order))
    ].copy()
    ablation.to_csv(RESULTS_ONLINE / "online_input_ablation.csv", index=False, encoding="utf-8-sig")
    baseline_order = ["ridge", "mlp", "lstm", "gru", "tcn", "transformer", "proposed_tcn"]
    baseline = all_metrics[
        (all_metrics["horizon_ms"] == 100)
        & (all_metrics["feature_set"] == "emg_causal_phase")
        & (all_metrics["seed"] == MAIN_SEED)
        & (all_metrics["model"].isin(baseline_order))
    ].copy()
    baseline.to_csv(RESULTS_ONLINE / "online_baseline_results.csv", index=False, encoding="utf-8-sig")
    per_activity = collect_csv(configs, "per_activity_torque_metrics.csv")
    per_activity = per_activity[
        (per_activity["model"] == "proposed_tcn")
        & (per_activity["horizon_ms"] == 100)
        & (per_activity["feature_set"] == "emg_causal_phase")
        & (per_activity["seed"] == MAIN_SEED)
    ].copy()
    per_activity.to_csv(RESULTS_ONLINE / "online_per_activity_results.csv", index=False, encoding="utf-8-sig")


def expected_full_run_specs() -> list[tuple[str, int, str, int]]:
    specs: set[tuple[str, int, str, int]] = set()
    for horizon in HORIZONS:
        specs.add(("proposed_tcn", horizon, "emg_causal_phase", MAIN_SEED))
    for feature_set in INPUT_SETS:
        specs.add(("proposed_tcn", 100, feature_set, MAIN_SEED))
    for model in BASELINES:
        specs.add((model, 100, "emg_causal_phase", MAIN_SEED))
    for seed in FULL_SEEDS:
        specs.add(("proposed_tcn", 100, "emg_causal_phase", seed))
    return sorted(specs)


def check_full_run_configs() -> list[str]:
    failures = []
    for model, horizon, feature_set, seed in expected_full_run_specs():
        run_dir = RESULTS_ONLINE / f"{model}_h{horizon}_{feature_set}_seed{seed}"
        cfg = load_config(run_dir)
        if cfg is None:
            failures.append(f"missing full run config: {run_dir.name}")
            continue
        if cfg.get("quick") is not False:
            failures.append(f"non-full result in final set: {run_dir.name}")
        reusable, reason = run_is_reusable(run_dir, model=model, horizon=horizon, feature_set=feature_set, seed=seed, quick=False)
        if not reusable:
            failures.append(f"incompatible full result {run_dir.name}: {reason}")
    return failures


def check_full_seed_csv() -> list[str]:
    path = RESULTS_ONLINE / "online_seed_stability.csv"
    if not path.exists():
        return ["missing online_seed_stability.csv"]
    df = pd.read_csv(path, encoding="utf-8-sig")
    seeds = sorted(int(x) for x in df["seed"].dropna().unique()) if not df.empty else []
    if seeds != FULL_SEEDS:
        return [f"online_seed_stability.csv must contain seeds {FULL_SEEDS}, got {seeds}"]
    return []


def check_full_bootstrap() -> list[str]:
    path = RESULTS_ONLINE / "online_bootstrap_ci.csv"
    if not path.exists():
        return ["missing online_bootstrap_ci.csv"]
    df = pd.read_csv(path, encoding="utf-8-sig")
    reps = sorted(int(x) for x in df["repetitions"].dropna().unique()) if not df.empty else []
    if reps != [1000]:
        return [f"online_bootstrap_ci.csv repetitions must be 1000, got {reps}"]
    return []


def check_comparison_status(full: bool) -> list[str]:
    path = RESULTS_ONLINE / "offline_online_comparison_status.json"
    if not path.exists():
        return ["missing offline_online_comparison_status.json"]
    status = json.loads(path.read_text(encoding="utf-8"))
    failures = []
    if status.get("config_match") is not True:
        failures.append("offline/online comparison config mismatch")
    if full and (status.get("offline_quick") is not False or status.get("online_quick") is not False):
        failures.append("full offline/online comparison contains quick result")
    return failures


def check_manifest_commits() -> list[str]:
    current = git_commit_hash()
    failures = []
    runtime_path = RESULTS_ONLINE / "streaming_runtime_summary.json"
    if runtime_path.exists():
        runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
        if runtime.get("runtime", {}).get("git_commit") != current:
            failures.append(f"streaming_runtime_summary git_commit is not current HEAD {current}")
    for model, horizon, feature_set, seed in expected_full_run_specs():
        manifest_path = RESULTS_ONLINE / f"{model}_h{horizon}_{feature_set}_seed{seed}" / "reproducibility_manifest.json"
        if not manifest_path.exists():
            failures.append(f"missing reproducibility manifest: {manifest_path.parent.name}")
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("git_commit_hash") != current and manifest.get("runtime", {}).get("git_commit") != current:
            failures.append(f"manifest git_commit is not current HEAD: {manifest_path.parent.name}")
    return failures


def validate_readiness(full: bool = False) -> dict[str, object]:
    def load_json(name: str) -> dict[str, object]:
        path = RESULTS_ONLINE / name
        if not path.exists():
            raise FileNotFoundError(path)
        return json.loads(path.read_text(encoding="utf-8"))

    prefix = load_json("online_prefix_validation.json")
    feature = load_json("streaming_feature_equivalence.json")
    model = load_json("streaming_model_equivalence.json")
    runtime = load_json("streaming_runtime_summary.json")
    failures = []
    if not prefix.get("prefix_invariance_pass"):
        failures.append("prefix validation failed")
    if not feature.get("online_compatible"):
        failures.append("streaming feature equivalence failed")
    if not model.get("prediction_match"):
        failures.append("actual model prediction equivalence failed")
    if not runtime.get("meets_20hz_update"):
        failures.append("20 Hz runtime deadline failed")
    for required in ["online_seed_stability.csv", "online_bootstrap_ci.csv", "offline_online_comparison.csv"]:
        if not (RESULTS_ONLINE / required).exists():
            failures.append(f"missing {required}")
    failures.extend(check_comparison_status(full))
    if full:
        failures.extend(check_full_run_configs())
        failures.extend(check_full_seed_csv())
        failures.extend(check_full_bootstrap())
        failures.extend(check_manifest_commits())
    return {
        "ready": len(failures) == 0,
        "failures": failures,
        "prefix": prefix,
        "feature_equivalence": feature,
        "model_equivalence": model,
        "runtime": runtime,
        "full_gate": full,
    }


def write_readiness_report(status: dict[str, object]) -> None:
    prefix = status["prefix"]
    feature = status["feature_equivalence"]
    model = status["model_equivalence"]
    runtime = status["runtime"]
    latency = pd.read_csv(RESULTS_ONLINE / "realtime_latency.csv", encoding="utf-8-sig") if (RESULTS_ONLINE / "realtime_latency.csv").exists() else pd.DataFrame()
    seed_ok = (RESULTS_ONLINE / "online_seed_stability.csv").exists()
    boot_ok = (RESULTS_ONLINE / "online_bootstrap_ci.csv").exists()
    final_line = "READY FOR FULL ONLINE SCI RUN" if status["ready"] else "NOT READY FOR FULL ONLINE SCI RUN"
    lines = [
        "# Final Online Readiness Report",
        "",
        "## Data source",
        "",
        "- raw PCM = original `电信号/*.pcm`",
        "- marker = unfilled `approx_3d_right_leg.csv`",
        "- torque proxy = offline reference label, not model input",
        "",
        "## Causality",
        "",
        f"- EMG prefix: {'PASS' if prefix.get('emg_prefix_invariance') else 'FAIL'}",
        f"- marker/contact prefix: {'PASS' if prefix.get('marker_contact_prefix_invariance') else 'FAIL'}",
        f"- phase prefix: {'PASS' if prefix.get('phase_prefix_invariance') else 'FAIL'}",
        f"- full feature prefix: {'PASS' if prefix.get('feature_prefix_invariance') else 'FAIL'}",
        "",
        "## Streaming equivalence",
        "",
        f"- cleaned EMG max diff: {feature.get('cleaned_emg_max_abs_difference')}",
        f"- engineered EMG max diff: {feature.get('engineered_emg_max_abs_difference')}",
        f"- contact max diff: {feature.get('contact_max_abs_difference')}",
        f"- phase max diff: {feature.get('phase_max_abs_difference')}",
        f"- full feature max diff: {feature.get('full_feature_max_abs_difference')}",
        f"- status: {'PASS' if feature.get('online_compatible') else 'FAIL'}",
        "",
        "## Actual trained model",
        "",
        f"- checkpoint: `{model.get('checkpoint_path')}`",
        f"- predictions compared: {model.get('n_predictions_compared')}",
        f"- prediction max diff: {model.get('prediction_max_abs_difference')}",
        f"- prediction mean diff: {model.get('prediction_mean_abs_difference')}",
        f"- status: {'PASS' if model.get('prediction_match') else 'FAIL'}",
        "",
        "## Runtime",
        "",
    ]
    if not latency.empty:
        lines.append(latency.to_markdown(index=False))
        lines.append("")
    lines.extend(
        [
            f"- deadline miss rate: {runtime.get('deadline_miss_rate')}",
            f"- 20 Hz feasibility: {'PASS' if runtime.get('meets_20hz_update') else 'FAIL'}",
            "",
            "## Statistics",
            "",
            f"- online seed runner implemented: {'PASS' if seed_ok else 'FAIL'}",
            f"- online block bootstrap implemented: {'PASS' if boot_ok else 'FAIL'}",
            f"- full readiness gate: {'ENABLED' if status.get('full_gate') else 'quick gate only'}",
            "",
            "## Reproducibility",
            "",
            f"- git commit hash: `{runtime.get('runtime', {}).get('git_commit')}`",
            f"- Python: {runtime.get('runtime', {}).get('python')}",
            f"- PyTorch: {runtime.get('runtime', {}).get('torch')}",
            f"- CUDA: {runtime.get('runtime', {}).get('cuda_version')}",
            f"- GPU: {runtime.get('runtime', {}).get('gpu_name')}",
            "",
            final_line,
            "",
        ]
    )
    (RESULTS_ONLINE / "FINAL_ONLINE_READINESS_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    if not status["ready"]:
        raise RuntimeError("; ".join(status["failures"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Online-Causal SCI workflow.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--force-rerun", action="store_true")
    args = parser.parse_args()
    quick = args.quick or not args.full
    py = sys.executable

    RESULTS_ONLINE.mkdir(parents=True, exist_ok=True)
    run([py, str(ROOT / "audit_dataset.py")])
    run([py, str(ROOT / "splits.py")])
    write_alignment_report()
    validate_cmd = [py, str(ROOT / "online_pipeline" / "validate_online_pipeline.py")]
    if quick:
        validate_cmd.extend(["--sample-count", "12000", "--n-prefix-tests", "8"])
    run(validate_cmd)

    run_train(py, "proposed_tcn", 100, "emg_causal_phase", quick, force=args.force_rerun)
    run([py, str(ROOT / "online_pipeline" / "validate_streaming_model.py")])

    for horizon in HORIZONS:
        run_train(py, "proposed_tcn", horizon, "emg_causal_phase", quick, force=args.force_rerun and horizon != 100)
    for feature_set in INPUT_SETS:
        run_train(py, "proposed_tcn", 100, feature_set, quick, force=args.force_rerun and feature_set != "emg_causal_phase")
    for model in BASELINES:
        run_train(py, model, 100, "emg_causal_phase", quick, force=args.force_rerun and model != "proposed_tcn")

    compare_cmd = [py, str(ROOT / "online_pipeline" / "compare_offline_online.py"), "--quick" if quick else "--full"]
    run(compare_cmd)
    seed_cmd = [py, str(ROOT / "run_online_seed_stability.py")]
    if quick:
        seed_cmd.extend(["--quick", "--seeds", "2024", "2025"])
    run(seed_cmd)
    run([py, str(ROOT / "online_bootstrap_ci.py"), "--repetitions", "50" if quick else "1000"])
    bench_cmd = [py, str(ROOT / "online_pipeline" / "benchmark_realtime.py")]
    if quick:
        bench_cmd.append("--quick")
    run(bench_cmd)
    aggregate_online()
    status = validate_readiness(full=not quick)
    write_readiness_report(status)
    print("READY FOR FULL ONLINE SCI RUN" if status["ready"] else "NOT READY FOR FULL ONLINE SCI RUN")


if __name__ == "__main__":
    main()
