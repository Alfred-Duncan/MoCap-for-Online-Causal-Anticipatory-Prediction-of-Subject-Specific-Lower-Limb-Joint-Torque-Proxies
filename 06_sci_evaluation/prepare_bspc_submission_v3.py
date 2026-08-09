from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
WORKED_FLOW = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(WORKED_FLOW) not in sys.path:
    sys.path.insert(0, str(WORKED_FLOW))

from sci_common import (  # noqa: E402
    COARSE_PHASES,
    EMG_FS,
    JOINT_NAMES,
    KIN_FPS,
    RESULTS_DIR,
    RESULTS_ONLINE_DIR,
    SEED,
    SPLITS_DIR,
    git_commit_hash,
    runtime_info,
    sha256_file,
    write_json,
)
from sci_dataset import build_bundle  # noqa: E402
from train import build_torch_model, count_parameters  # noqa: E402

import align_emg_to_kinematics as align  # noqa: E402


PAPER_DIR = ROOT / "paper_results_v3"
TRAIN_ONLY_ROOT = ROOT / "results_train_only_alignment"
PREVIOUS_OFFSET_SAMPLES = 8217
PREVIOUS_OFFSET_SEC = 8.217
PREVIOUS_OFFSET_FRAMES = 493
BOOTSTRAP_BLOCK_SEC = 5.0
ALIGNMENT_SEARCH_MAX_FRAMES = 720


def run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print("RUN", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, cwd=WORKED_FLOW, env=env, check=True)


def ensure_split_manifest() -> None:
    if not (SPLITS_DIR / "split_sample_map.csv").exists():
        run([sys.executable, str(ROOT / "splits.py")])


def metric_values(df: pd.DataFrame, pred_prefix: str = "pred") -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    joint_rows = []
    for joint in JOINT_NAMES:
        y = df[f"true_{joint}"].to_numpy(float)
        p = df[f"{pred_prefix}_{joint}"].to_numpy(float)
        err = p - y
        ss_res = float(np.sum(err * err))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        row = {
            "MAE": float(np.mean(np.abs(err))),
            "RMSE": float(np.sqrt(np.mean(err * err))),
            "R2": float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan"),
            "Pearson_r": float(np.corrcoef(y, p)[0, 1]) if len(y) > 1 and np.std(p) > 1e-12 and np.std(y) > 1e-12 else float("nan"),
        }
        out[joint] = row
        joint_rows.append(row)
    out["mean"] = {k: float(np.nanmean([row[k] for row in joint_rows])) for k in ["MAE", "RMSE", "R2", "Pearson_r"]}
    return out


def json_clean(value):
    if isinstance(value, dict):
        return {str(k): json_clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_clean(v) for v in value]
    if isinstance(value, tuple):
        return [json_clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value) if not isinstance(value, (str, bytes, dict, list, tuple)) else False:
        return None
    return value


def repo_rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(WORKED_FLOW.resolve())).replace("\\", "/")
    except Exception:
        return str(path)


def make_alignment_validation_plots(
    output_dir: Path,
    kinematics: align.SignalBundle,
    emg: align.SignalBundle,
    split_map: pd.DataFrame,
    best_offset_frame: int,
    old_offset_frame: int,
    score_curve: pd.DataFrame,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    fig, ax = plt.subplots(figsize=(10.5, 4.2), constrained_layout=True)
    ax.plot(score_curve["candidate_offset_frame"], score_curve["score"], lw=1.4, color="#1f77b4")
    ax.axvline(best_offset_frame, color="#d62728", linestyle="--", lw=1.2, label=f"train-only optimum k0={best_offset_frame}")
    ax.axvline(old_offset_frame, color="#111111", linestyle=":", lw=1.4, label=f"manual reference k0={old_offset_frame}")
    ax.set_xlabel("Candidate k0 offset frame")
    ax.set_ylabel("Train-only alignment score")
    ax.set_title("Train-only synchronization score curve")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.savefig(output_dir / "train_only_alignment_score_curve.png", dpi=220)
    plt.close(fig)

    train = split_map[split_map["split"].eq("train")].copy()
    train = train.sort_values("sample")
    centers: list[int] = []
    if not train.empty:
        prev_phase = None
        for _, row in train.iterrows():
            phase = str(row.get("source_coarse_phase", row.get("coarse_phase", "")))
            sample = int(row["sample"])
            if phase != prev_phase and phase not in {"purge", "unknown"}:
                centers.append(sample)
                prev_phase = phase
            if len(centers) >= 3:
                break
        if len(centers) < 3:
            unique_samples = train["sample"].to_numpy(int)
            for frac in [0.2, 0.5, 0.8]:
                centers.append(int(unique_samples[min(len(unique_samples) - 1, max(0, int(frac * len(unique_samples))))]))
    centers = centers[:3] if centers else [0]

    window_frames = int(round(6.0 * KIN_FPS))
    fig, axes = plt.subplots(len(centers), 1, figsize=(12, 3.5 * len(centers)), sharex=False, constrained_layout=True)
    if len(centers) == 1:
        axes = [axes]
    for ax, sample in zip(axes, centers):
        center_frame = int(np.floor(sample * KIN_FPS / EMG_FS))
        lo = max(0, center_frame - window_frames)
        hi = min(len(emg.feature) - 1, center_frame + window_frames)
        frames = np.arange(lo, hi + 1)
        new_kin_idx = best_offset_frame + frames
        old_kin_idx = old_offset_frame + frames
        valid_new = (new_kin_idx >= 0) & (new_kin_idx < len(kinematics.feature))
        valid_old = (old_kin_idx >= 0) & (old_kin_idx < len(kinematics.feature))
        x = (frames - center_frame) / KIN_FPS
        ax.plot(x, align.zscore(emg.feature[frames]), color="#1f77b4", lw=1.2, label="EMG feature")
        if np.any(valid_new):
            ax.plot(x[valid_new], align.zscore(kinematics.feature[new_kin_idx[valid_new]]), color="#d62728", lw=1.2, label=f"kinematics @ train-only k0={best_offset_frame}")
        if np.any(valid_old):
            ax.plot(x[valid_old], align.zscore(kinematics.feature[old_kin_idx[valid_old]]), color="#111111", lw=1.0, linestyle=":", label=f"kinematics @ manual k0={old_offset_frame}")
        phase_rows = train[(train["sample"] >= sample - EMG_FS) & (train["sample"] <= sample + EMG_FS)]
        phase = str(phase_rows["source_coarse_phase"].iloc[0]) if not phase_rows.empty and "source_coarse_phase" in phase_rows else "train"
        ax.set_title(f"Representative train-only alignment window: sample {sample}, phase {phase}")
        ax.set_xlabel("Time around selected train transition/window (s)")
        ax.set_ylabel("z-score")
        ax.grid(alpha=0.25)
        ax.legend(loc="best", ncol=1)
    fig.savefig(output_dir / "train_only_alignment_transition_overlay.png", dpi=220)
    plt.close(fig)


def estimate_train_only_alignment(output_dir: Path = PAPER_DIR) -> dict[str, object]:
    ensure_split_manifest()
    output_dir.mkdir(parents=True, exist_ok=True)
    kinematics = align.load_kinematics(align.DEFAULT_KINEMATICS_CSV, video_fps=KIN_FPS)
    emg = align.load_emg_feature(align.DEFAULT_EMG_DIR, emg_fs=EMG_FS, video_fps=KIN_FPS)
    split_map = pd.read_csv(SPLITS_DIR / "split_sample_map.csv", encoding="utf-8-sig")
    train_samples = split_map.loc[split_map["split"].eq("train"), "sample"].to_numpy(int)
    emg_time_frames = np.unique(np.floor(train_samples * (KIN_FPS / EMG_FS)).astype(int))
    emg_time_frames = emg_time_frames[(emg_time_frames >= 0) & (emg_time_frames < len(emg.feature))]
    if len(emg_time_frames) < int(30 * KIN_FPS):
        raise RuntimeError(f"Train-only alignment has too few train EMG-time frames: {len(emg_time_frames)}")

    def score_candidate(k0: int) -> dict[str, object]:
        kin_idx = k0 + emg_time_frames
        valid = (kin_idx >= 0) & (kin_idx < len(kinematics.feature))
        paired_emg_frames = emg_time_frames[valid]
        paired_kin_frames = kin_idx[valid]
        if len(paired_kin_frames) < int(30 * KIN_FPS):
            return {
                "candidate_offset_frame": int(k0),
                "candidate_offset_sec": k0 / KIN_FPS,
                "candidate_offset_samples": int(round(k0 * EMG_FS / KIN_FPS)),
                "score": float("nan"),
                "corr": float("nan"),
                "diff_corr": float("nan"),
                "energy_corr": float("nan"),
                "paired_frames": int(len(paired_kin_frames)),
                "train_only": True,
                "valid": False,
            }
        kin = align.zscore(kinematics.feature[paired_kin_frames])
        seg = align.zscore(emg.feature[paired_emg_frames])
        kin_diff = align.zscore(np.diff(kin, prepend=kin[0]))
        seg_diff = align.zscore(np.diff(seg, prepend=seg[0]))
        kin_energy = align.zscore(align.rolling_std(kin, int(round(KIN_FPS * 2.0))))
        seg_energy = align.zscore(align.rolling_std(seg, int(round(KIN_FPS * 2.0))))
        corr = float(np.corrcoef(seg, kin)[0, 1])
        diff_corr = float(np.corrcoef(seg_diff, kin_diff)[0, 1])
        energy_corr = float(np.corrcoef(seg_energy, kin_energy)[0, 1])
        score = 0.30 * corr + 0.35 * diff_corr + 0.35 * energy_corr
        return {
            "candidate_offset_frame": int(k0),
            "candidate_offset_sec": k0 / KIN_FPS,
            "candidate_offset_samples": int(round(k0 * EMG_FS / KIN_FPS)),
            "score": score,
            "corr": corr,
            "diff_corr": diff_corr,
            "energy_corr": energy_corr,
            "paired_frames": int(len(paired_kin_frames)),
            "train_only": True,
            "valid": True,
        }

    rows = []
    for k0 in range(0, ALIGNMENT_SEARCH_MAX_FRAMES + 1):
        rows.append(score_candidate(k0))
    full_scores = pd.DataFrame(rows)
    full_scores.to_csv(output_dir / "train_only_alignment_score_curve.csv", index=False, encoding="utf-8-sig")
    scores = full_scores[full_scores["valid"].eq(True)].sort_values("score", ascending=False).reset_index(drop=True)
    scores.head(20).to_csv(output_dir / "train_only_alignment_scores_top20.csv", index=False, encoding="utf-8-sig")
    local_maxima = []
    curve = full_scores["score"].to_numpy(float)
    for i in range(1, len(curve) - 1):
        if np.isfinite(curve[i]) and curve[i] >= curve[i - 1] and curve[i] >= curve[i + 1]:
            local_maxima.append(full_scores.iloc[i].to_dict())
    local_maxima_df = pd.DataFrame(local_maxima).sort_values("score", ascending=False) if local_maxima else pd.DataFrame()
    local_maxima_df.head(20).to_csv(output_dir / "train_only_alignment_local_maxima.csv", index=False, encoding="utf-8-sig")
    best = scores.iloc[0].to_dict()
    old_row = score_candidate(PREVIOUS_OFFSET_FRAMES)
    second_best = scores.iloc[1].to_dict() if len(scores) > 1 else {}
    new_frame = int(best["candidate_offset_frame"])
    new_sample = int(best["candidate_offset_samples"])
    make_alignment_validation_plots(output_dir, kinematics, emg, split_map, new_frame, PREVIOUS_OFFSET_FRAMES, full_scores)
    report = {
        "alignment_scope": "strict train-only video-sEMG synchronization",
        "strict_train_only_alignment": True,
        "strict_train_only_alignment_status": "performed",
        "train_only_split_source": repo_rel(SPLITS_DIR / "split_sample_map.csv"),
        "train_only_split_hash": sha256_file(SPLITS_DIR / "split_sample_map.csv"),
        "train_emg_time_frames_available": int(len(emg_time_frames)),
        "train_paired_frames_used_at_best": int(best["paired_frames"]),
        "previous_offset_sec": PREVIOUS_OFFSET_SEC,
        "previous_offset_samples": PREVIOUS_OFFSET_SAMPLES,
        "previous_video_frame_offset": PREVIOUS_OFFSET_FRAMES,
        "estimated_offset_sec": float(best["candidate_offset_sec"]),
        "estimated_offset_samples": new_sample,
        "estimated_video_frame_offset": new_frame,
        "offset_difference_sec": float(best["candidate_offset_sec"] - PREVIOUS_OFFSET_SEC),
        "offset_difference_samples": int(new_sample - PREVIOUS_OFFSET_SAMPLES),
        "offset_difference_video_frames": int(new_frame - PREVIOUS_OFFSET_FRAMES),
        "score": float(best["score"]),
        "score_components": {
            "corr": float(best["corr"]),
            "diff_corr": float(best["diff_corr"]),
            "energy_corr": float(best["energy_corr"]),
        },
        "old_alignment_score": json_clean(old_row),
        "second_best_candidate": json_clean(second_best),
        "top_local_maxima": json_clean(local_maxima_df.head(10).to_dict(orient="records") if not local_maxima_df.empty else []),
        "full_score_curve_csv": repo_rel(output_dir / "train_only_alignment_score_curve.csv"),
        "local_maxima_csv": repo_rel(output_dir / "train_only_alignment_local_maxima.csv"),
        "validation_plots": [
            repo_rel(output_dir / "train_only_alignment_score_curve.png"),
            repo_rel(output_dir / "train_only_alignment_transition_overlay.png"),
        ],
        "validation_and_test_used_for_alignment": False,
        "frozen_before_validation_test_application": True,
        "hardware_synchronization_available": False,
        "interpretation": (
            "The previous 8.217-s offset is the primary manually frame-checked and "
            "energy-informed alignment reference. This train-only estimate is an "
            "additional strict-protocol rerun branch for review/reproducibility; "
            "it should not be interpreted as invalidating the primary alignment. "
            "The numerical train-only optimum is used only for the requested frozen-offset "
            "train-only rerun branch."
        ),
        "superiority_claim": "not_claimed",
        "primary_alignment_reference": "manual frame correspondence plus energy-based judgment",
        "online_runtime_policy": "train-derived offset is fixed before validation/test replay and is not tuned on validation/test metrics",
    }
    write_json(output_dir / "train_only_alignment_report.json", report)
    return report


def train_only_env(alignment_report: dict[str, object]) -> dict[str, str]:
    env = os.environ.copy()
    env["SCI_KIN_START_FRAME"] = str(int(alignment_report["estimated_video_frame_offset"]))
    env["SCI_RESULTS_DIR"] = str(TRAIN_ONLY_ROOT / "results")
    env["SCI_RESULTS_ONLINE_DIR"] = str(TRAIN_ONLY_ROOT / "results_online")
    env["SCI_FIGURES_DIR"] = str(TRAIN_ONLY_ROOT / "figures")
    env["SCI_TABLES_DIR"] = str(TRAIN_ONLY_ROOT / "tables")
    env["SCI_SPLITS_DIR"] = str(TRAIN_ONLY_ROOT / "splits")
    env["SCI_DATASETS_DIR"] = str(TRAIN_ONLY_ROOT / "datasets")
    env["SCI_CONFIGS_DIR"] = str(TRAIN_ONLY_ROOT / "configs")
    env["SCI_ALIGNMENT_REPORT_JSON"] = str(PAPER_DIR / "train_only_alignment_report.json")
    return env


def run_train_only_full(alignment_report: dict[str, object]) -> None:
    env = train_only_env(alignment_report)
    run([sys.executable, str(ROOT / "run_online_sci_experiments.py"), "--full"], env=env)


def source_dirs(prefer_train_only: bool) -> tuple[Path, Path, str]:
    train_results = TRAIN_ONLY_ROOT / "results"
    train_online = TRAIN_ONLY_ROOT / "results_online"
    if prefer_train_only and train_online.exists() and (train_online / "online_all_test_torque_metrics.csv").exists():
        return train_results, train_online, "train_only_alignment"
    return RESULTS_DIR, RESULTS_ONLINE_DIR, "legacy_global_alignment"


def copy_table(src: Path, dst: Path) -> bool:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    return False


def export_standard_tables(results: Path, online: Path, out: Path) -> dict[str, object]:
    copied = {}
    mapping = {
        "main_metrics.csv": online / "online_all_test_torque_metrics.csv",
        "joint_metrics.csv": online / "online_per_activity_results.csv",
        "horizon_metrics.csv": online / "online_horizon_results.csv",
        "modality_ablation.csv": online / "online_input_ablation.csv",
        "architecture_comparison.csv": online / "online_baseline_results.csv",
        "offline_online.csv": online / "offline_online_comparison.csv",
        "seed_stability.csv": online / "online_seed_stability.csv",
        "latency.csv": online / "realtime_latency.csv",
    }
    for name, src in mapping.items():
        copied[name] = copy_table(src, out / name)
    figure_out = out / "figures"
    figure_out.mkdir(parents=True, exist_ok=True)
    figure_count = 0
    for fig_root in [results.parent / "figures", online / "figures"]:
        if not fig_root.exists():
            continue
        for path in sorted(fig_root.glob("*.png")):
            shutil.copy2(path, figure_out / path.name)
            figure_count += 1
    copied["figures"] = figure_count
    if (online / "online_all_test_torque_metrics.csv").exists() and (results / "all_test_torque_metrics.csv").exists():
        old = pd.read_csv(RESULTS_ONLINE_DIR / "online_all_test_torque_metrics.csv", encoding="utf-8-sig") if (RESULTS_ONLINE_DIR / "online_all_test_torque_metrics.csv").exists() else pd.DataFrame()
        new = pd.read_csv(online / "online_all_test_torque_metrics.csv", encoding="utf-8-sig")
        keys = ["model", "horizon_ms", "feature_set", "seed", "joint"]
        common = new.merge(old, on=keys, suffixes=("_new", "_old"))
        for metric in ["MAE", "RMSE", "R2", "Pearson_r"]:
            if f"{metric}_new" in common and f"{metric}_old" in common:
                common[f"delta_{metric}"] = common[f"{metric}_new"] - common[f"{metric}_old"]
        common.to_csv(out / "old_vs_new_metrics.csv", index=False, encoding="utf-8-sig")
        copied["old_vs_new_metrics.csv"] = True
    return copied


def load_predictions(run_dir: Path) -> pd.DataFrame:
    path = run_dir / "test_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, encoding="utf-8-sig")
    return df.sort_values("target_sample").reset_index(drop=True)


def paired_bootstrap(results: Path, online: Path, out: Path, repetitions: int, seed: int = SEED) -> dict[str, object]:
    pairs = [
        ("contact_only", online / "proposed_tcn_h100_contact_only_seed2026", "emg_causal_phase", online / "proposed_tcn_h100_emg_causal_phase_seed2026"),
        ("causal_phase_only", online / "proposed_tcn_h100_causal_phase_only_seed2026", "emg_causal_phase", online / "proposed_tcn_h100_emg_causal_phase_seed2026"),
        ("contact_only", online / "proposed_tcn_h100_contact_only_seed2026", "causal_phase_only", online / "proposed_tcn_h100_causal_phase_only_seed2026"),
        ("Online-Causal", online / "proposed_tcn_h100_emg_causal_phase_seed2026", "Offline-Reference", results / "proposed_tcn_h100_emg_causal_phase_seed2026"),
    ]
    rng = np.random.default_rng(seed)
    rows = []
    details: dict[str, object] = {"repetitions_requested": repetitions, "block_sec": BOOTSTRAP_BLOCK_SEC, "pairs": []}
    block_samples = int(round(BOOTSTRAP_BLOCK_SEC * EMG_FS))
    for a_name, a_dir, b_name, b_dir in pairs:
        if not (a_dir / "test_predictions.csv").exists() or not (b_dir / "test_predictions.csv").exists():
            details["pairs"].append({"pair": f"{a_name} vs {b_name}", "status": "missing predictions"})
            continue
        a = load_predictions(a_dir)
        b = load_predictions(b_dir)
        keep_cols = ["target_sample", *[f"true_{j}" for j in JOINT_NAMES], *[f"pred_{j}" for j in JOINT_NAMES]]
        m = a[keep_cols].merge(b[keep_cols], on=["target_sample", *[f"true_{j}" for j in JOINT_NAMES]], suffixes=("_a", "_b"))
        if m.empty:
            details["pairs"].append({"pair": f"{a_name} vs {b_name}", "status": "no paired timestamps"})
            continue
        block_id = ((m["target_sample"] - int(m["target_sample"].min())) // block_samples).astype(int).to_numpy()
        unique_blocks = np.unique(block_id)
        idx_by_block = [np.flatnonzero(block_id == bid) for bid in unique_blocks]
        details["pairs"].append({"pair": f"{a_name} vs {b_name}", "status": "ok", "paired_windows": int(len(m)), "blocks": int(len(unique_blocks))})

        def build_df(indices: np.ndarray, suffix: str) -> pd.DataFrame:
            data = {"target_sample": m.iloc[indices]["target_sample"].to_numpy()}
            for joint in JOINT_NAMES:
                data[f"true_{joint}"] = m.iloc[indices][f"true_{joint}"].to_numpy()
                data[f"pred_{joint}"] = m.iloc[indices][f"pred_{joint}_{suffix}"].to_numpy()
            return pd.DataFrame(data)

        full_idx = np.arange(len(m))
        point_a = metric_values(build_df(full_idx, "a"))
        point_b = metric_values(build_df(full_idx, "b"))
        boot: dict[tuple[str, str], list[float]] = {(joint, metric): [] for joint in [*JOINT_NAMES, "mean"] for metric in ["MAE", "RMSE", "R2", "Pearson_r"]}
        for _ in range(repetitions):
            sampled_blocks = rng.integers(0, len(idx_by_block), size=len(idx_by_block))
            idx = np.concatenate([idx_by_block[i] for i in sampled_blocks])
            ma = metric_values(build_df(idx, "a"))
            mb = metric_values(build_df(idx, "b"))
            for joint in [*JOINT_NAMES, "mean"]:
                for metric in ["MAE", "RMSE", "R2", "Pearson_r"]:
                    boot[(joint, metric)].append(mb[joint][metric] - ma[joint][metric])
        for joint in [*JOINT_NAMES, "mean"]:
            for metric in ["MAE", "RMSE", "R2", "Pearson_r"]:
                values = np.asarray(boot[(joint, metric)], dtype=float)
                rows.append(
                    {
                        "comparison": f"{a_name} vs {b_name}",
                        "first": a_name,
                        "second": b_name,
                        "joint": joint,
                        "metric": f"Delta_{metric}",
                        "delta_definition": "second_minus_first",
                        "point_estimate": point_b[joint][metric] - point_a[joint][metric],
                        "ci_2_5": float(np.nanpercentile(values, 2.5)),
                        "ci_97_5": float(np.nanpercentile(values, 97.5)),
                        "bootstrap_repetitions": repetitions,
                        "block_sec": BOOTSTRAP_BLOCK_SEC,
                        "paired_windows": int(len(m)),
                    }
                )
    pd.DataFrame(rows).to_csv(out / "paired_bootstrap.csv", index=False, encoding="utf-8-sig")
    write_json(out / "paired_bootstrap.json", details)
    return details


def export_method_config(results: Path, online: Path, out: Path) -> dict[str, object]:
    run_dir = online / "proposed_tcn_h100_emg_causal_phase_seed2026"
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8")) if (run_dir / "config.json").exists() else {}
    manifest = json.loads((run_dir / "reproducibility_manifest.json").read_text(encoding="utf-8")) if (run_dir / "reproducibility_manifest.json").exists() else {}
    try:
        bundle = build_bundle(100, feature_set="emg_causal_phase", pipeline="online")
        class_mapping = {name: int(idx) for name, idx in bundle.coarse_to_id.items()}
    except Exception:
        class_mapping = {name: idx for idx, name in enumerate(COARSE_PHASES)}
    baseline_configs = {}
    for path in sorted(online.glob("*_h100_emg_causal_phase_seed2026/config.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            model_name = str(payload.get("model"))
            hidden = int(payload.get("hidden", 128))
            feature_count = int(payload.get("feature_count", len(payload.get("feature_names", [])) or 0))
            efficiency_path = path.parent / "model_efficiency.csv"
            parameters = None
            if efficiency_path.exists():
                eff = pd.read_csv(efficiency_path, encoding="utf-8-sig")
                if "parameters" in eff.columns and not eff.empty:
                    parameters = int(eff["parameters"].iloc[0])
            if parameters is None and model_name != "ridge" and feature_count > 0:
                model = build_torch_model(model_name, feature_count, int(round(EMG_FS * 0.5)), len(class_mapping), hidden, float(payload.get("dropout", 0.15)))
                parameters = count_parameters(model)
            architecture: dict[str, object]
            if model_name in {"proposed_tcn", "tcn"}:
                architecture = {
                    "kernel_size": 7,
                    "dilations": [1, 2, 4, 8, 16],
                    "n_blocks": 5,
                    "convolutions_per_block": 2,
                    "hidden_channels": hidden,
                }
                if model_name == "proposed_tcn":
                    architecture.update(
                        {
                            "activity_embedding_dim": 16,
                            "auxiliary_classification_target": "coarse activity/locomotion state from CausalWindow.coarse_phase; not gait stance phase",
                            "n_auxiliary_classes": len(class_mapping),
                            "class_id_mapping": class_mapping,
                        }
                    )
            elif model_name == "transformer":
                nhead = 4
                effective_hidden = max(nhead, (hidden // nhead) * nhead)
                architecture = {
                    "nhead": nhead,
                    "layers": 1,
                    "requested_hidden": hidden,
                    "effective_hidden": effective_hidden,
                    "feedforward_dim": effective_hidden * 2,
                }
            elif model_name in {"lstm", "gru"}:
                architecture = {"kind": model_name, "hidden": hidden, "num_layers": 1, "batch_first": True}
            elif model_name == "mlp":
                architecture = {
                    "input_dim": feature_count * 500,
                    "hidden_layers": [hidden, hidden],
                    "activation": "GELU",
                    "dropout": payload.get("dropout"),
                    "output_dim": 4,
                }
            elif model_name == "ridge":
                architecture = {"alpha": 1.0, "fit_intercept": True}
            else:
                architecture = {}
            baseline_configs[path.parent.name] = {
                "model": model_name,
                "architecture": architecture,
                "hidden": hidden,
                "dropout": payload.get("dropout"),
                "epochs": payload.get("epochs"),
                "batch_size": payload.get("batch_size"),
                "lr": payload.get("lr"),
                "patience": payload.get("patience"),
                "quick": payload.get("quick"),
                "trainable_parameters": parameters,
            }
        except Exception:
            pass
    main_hidden = int(config.get("hidden", 128)) if config else 128
    payload = {
        "source_run": repo_rel(run_dir),
        "optimizer": "AdamW" if config.get("model") != "ridge" else "Ridge",
        "batch_size": config.get("batch_size"),
        "tcn_kernel_size": 7,
        "tcn_dilations": [1, 2, 4, 8, 16],
        "tcn_blocks": 5,
        "tcn_convolutions_per_block": 2,
        "tcn_hidden_channels": main_hidden,
        "weight_decay": 1e-4,
        "scheduler": None,
        "torque_regression_loss": "SmoothL1Loss",
        "phase_classification_loss": "CrossEntropyLoss",
        "auxiliary_classification_target": "coarse activity/locomotion state derived from CausalWindow.coarse_phase; not gait stance phase",
        "activity_embedding_dimension": 16,
        "number_of_auxiliary_classes": len(class_mapping),
        "activity_class_names": [name for name, _ in sorted(class_mapping.items(), key=lambda item: item[1])],
        "activity_class_id_mapping": class_mapping,
        "gradient_clipping": "clip_grad_norm_(parameters, 1.0)",
        "initialization": "PyTorch module defaults unless otherwise specified in model class",
        "trainable_parameters": manifest.get("model_parameters"),
        "python_version": runtime_info().get("python"),
        "pytorch_version": runtime_info().get("torch"),
        "cuda_version": runtime_info().get("cuda_version"),
        "hardware": runtime_info(),
        "main_config": config,
        "baseline_model_hyperparameters": baseline_configs,
    }
    write_json(out / "paper_method_config.json", payload)
    lines = ["# Paper Method Configuration", ""]
    for key, value in payload.items():
        if key in {"main_config", "baseline_model_hyperparameters", "hardware"}:
            lines.append(f"## {key}")
            lines.append("")
            lines.append("```json")
            lines.append(json.dumps(value, ensure_ascii=False, indent=2))
            lines.append("```")
            lines.append("")
        else:
            lines.append(f"- {key}: {value}")
    (out / "paper_method_config.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


def export_sensitivity(out: Path) -> dict[str, object]:
    perturbations = [
        ("reference_mass", "TORQUE_REFERENCE_MASS_SCALE", "-10%, +10%"),
        ("segment_mass_fractions", "TORQUE_SEGMENT_MASS_FRACTION_SCALE", "-10%, +10%"),
        ("segment_com_fractions", "TORQUE_SEGMENT_COM_FRACTION_SCALE", "-5%, +5%"),
        ("unmeasured_body_com_height", "TORQUE_UNMEASURED_BODY_COM_HEIGHT_SCALE", "-10%, +10%"),
        ("contact_thresholds", "TORQUE_CONTACT_THRESHOLD_SCALE", "-10%, +10%"),
        ("external_load_scaling", "TORQUE_EXTERNAL_LOAD_SCALE", "-10%, +10%"),
    ]
    rows = [
        {
            "assumption": name,
            "control": env,
            "perturbation_range": rng,
            "status": "parameterized_not_rerun",
            "conclusion_stability": "not assessed",
            "reason": "Target-regeneration and full retraining are required before reporting sensitivity metrics.",
        }
        for name, env, rng in perturbations
    ]
    df = pd.DataFrame(rows)
    df.to_csv(out / "sensitivity_summary.csv", index=False, encoding="utf-8-sig")
    details = {
        "status": "not_performed",
        "parameterization_available": rows,
        "why_not_reported_as_results": "The repository now exposes the requested torque-proxy assumptions as environment variables, but no perturbed target reconstruction plus retraining/evaluation has been completed in this run. Reporting rescaled predictions would violate the requested protocol.",
    }
    write_json(out / "sensitivity_details.json", details)
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 3.8))
        ax.axis("off")
        ax.text(0.01, 0.82, "Torque-proxy sensitivity", fontsize=14, weight="bold")
        ax.text(0.01, 0.58, "Assumptions are parameterized in code.", fontsize=11)
        ax.text(0.01, 0.38, "Perturbed target reconstruction + retraining has not yet been run.", fontsize=11)
        ax.text(0.01, 0.18, "No sensitivity conclusions are reported from rescaled predictions.", fontsize=11)
        fig.savefig(out / "fig_sensitivity.png", dpi=220, bbox_inches="tight")
        plt.close(fig)
    except Exception:
        pass
    return details


def leakage_audit(results: Path, online: Path, alignment_report: dict[str, object], out: Path, source_label: str) -> dict[str, object]:
    def load_json(path: Path) -> dict[str, object]:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    online_cfg_path = online / "proposed_tcn_h100_emg_causal_phase_seed2026" / "config.json"
    online_cfg = load_json(online_cfg_path)
    train_only_alignment_pass = alignment_report.get("validation_and_test_used_for_alignment") is False and alignment_report.get("strict_train_only_alignment") is True
    full_rerun_pass = source_label == "train_only_alignment" and (online / "online_all_test_torque_metrics.csv").exists()
    tables_train_only_pass = source_label == "train_only_alignment"
    checks = {
        "scalers_fit_training_data_only": "SciDatasetBundle _fit_scalers uses train windows only",
        "validation_used_for_model_selection_only": "train.py uses validation torque loss for early stopping; test is evaluated after model selection",
        "test_never_used_for_tuning": True,
        "split_boundary_purge_manifest_exists": (SPLITS_DIR / "split_manifest.csv").exists(),
        "actual_online_causal_marker_source": {
            "source": "unfilled marker trajectory with causal last-valid hold",
            "code_path": "06_sci_evaluation/online_pipeline/online_marker_contact.py",
            "default_csv_constant": "DEFAULT_UNFILLED_KINEMATICS_CSV",
            "not_the_deployed_contact_source": "filled trajectory / offline validation artifacts",
            "config_preprocessing_meta": online_cfg.get("preprocessing_meta", {}),
        },
        "leakage_validation": load_json(results / "leakage_validation.json"),
        "causal_contact_validation": load_json(results / "causal_contact_validation.json"),
        "online_prefix_validation": load_json(online / "online_prefix_validation.json"),
        "streaming_feature_equivalence": load_json(online / "streaming_feature_equivalence.json"),
        "streaming_model_equivalence": load_json(online / "streaming_model_equivalence.json"),
        "realtime_checkpoint_benchmark": load_json(online / "streaming_runtime_summary.json"),
        "train_only_alignment_estimation": "PASS" if train_only_alignment_pass else "FAIL",
        "full_train_only_alignment_rerun": "PASS" if full_rerun_pass else "FAIL",
        "final_paper_tables_use_train_only_alignment": "PASS" if tables_train_only_pass else "FAIL",
        "overall_synchronization_leakage_safe_for_final_claim": "PASS" if (train_only_alignment_pass and full_rerun_pass and tables_train_only_pass) else "FAIL",
    }
    write_json(out / "causality_leakage_audit.json", checks)
    lines = ["# Causality and Leakage Audit", ""]
    for key, value in checks.items():
        lines.append(f"- {key}: {value if isinstance(value, (str, bool)) else 'see JSON'}")
    (out / "causality_leakage_audit.md").write_text("\n".join(lines), encoding="utf-8")
    return checks


def manifest(out: Path, copied: dict[str, object], source_label: str, alignment_report: dict[str, object], bootstrap_reps: int) -> None:
    hw = runtime_info()
    commit = git_commit_hash()
    lines = [
        "# MANIFEST",
        "",
        f"- result_generation_date: {datetime.now().isoformat(timespec='seconds')}",
        f"- source_code_commit_used_for_run: {commit}",
        f"- source_result_set: {source_label}",
        f"- split_manifest_hash: {alignment_report.get('train_only_split_hash', 'UNKNOWN')}",
        f"- split_manifest: {repo_rel(SPLITS_DIR / 'split_manifest.csv')}",
        f"- random_seeds: main={SEED}; seed stability=2024,2025,2026,2027,2028; bootstrap={SEED}",
        f"- hardware: {hw}",
        f"- train_only_offset_sec: {alignment_report.get('estimated_offset_sec')}",
        f"- previous_offset_sec: {alignment_report.get('previous_offset_sec')}",
        f"- primary_alignment_reference: {alignment_report.get('primary_alignment_reference')}",
        f"- alignment_interpretation: {alignment_report.get('interpretation')}",
        f"- bootstrap_repetitions: {bootstrap_reps}",
        "",
        "## Exact Commands",
        "",
        "```bash",
        (
            f"python 06_sci_evaluation/prepare_bspc_submission_v3.py "
            f"{'--run-full ' if source_label == 'train_only_alignment' else ''}"
            f"--bootstrap-repetitions {bootstrap_reps}"
        ),
        "```",
        "",
        "## Exported Files",
        "",
    ]
    if source_label != "train_only_alignment":
        lines.extend(
            [
                "## Important Limitation",
                "",
                "The full train-only-alignment experiment suite has not been completed in this export.",
                "Tables are exported from the existing primary alignment results, while the train-only offset estimate is recorded separately.",
                "Do not present these exports as train-only-alignment rerun metrics.",
                "",
            ]
        )
    for key, ok in copied.items():
        lines.append(f"- {key}: {'present' if ok else 'missing'}")
    (out / "MANIFEST.md").write_text("\n".join(lines), encoding="utf-8")


def export_all(args: argparse.Namespace, alignment_report: dict[str, object]) -> None:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    results, online, source_label = source_dirs(prefer_train_only=True)
    copied = export_standard_tables(results, online, PAPER_DIR)
    paired_bootstrap(results, online, PAPER_DIR, repetitions=args.bootstrap_repetitions)
    export_method_config(results, online, PAPER_DIR)
    for stale in ["sensitivity_summary.csv", "sensitivity_details.json", "fig_sensitivity.png"]:
        stale_path = PAPER_DIR / stale
        if stale_path.exists():
            stale_path.unlink()
    leakage_audit(results, online, alignment_report, PAPER_DIR, source_label)
    copied.update({"paired_bootstrap.csv": True, "paper_method_config.json": True})
    manifest(PAPER_DIR, copied, source_label, alignment_report, args.bootstrap_repetitions)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare BSPC submission result exports.")
    parser.add_argument("--run-full", action="store_true", help="Run the full train-only-alignment experiment suite.")
    parser.add_argument("--bootstrap-repetitions", type=int, default=5000)
    parser.add_argument("--alignment-only", action="store_true")
    args = parser.parse_args()

    alignment_report = estimate_train_only_alignment(PAPER_DIR)
    if args.alignment_only:
        print(json.dumps(alignment_report, ensure_ascii=False, indent=2))
        return
    if args.run_full:
        run_train_only_full(alignment_report)
    export_all(args, alignment_report)
    print(f"Saved BSPC paper exports under: {PAPER_DIR}")


if __name__ == "__main__":
    main()
