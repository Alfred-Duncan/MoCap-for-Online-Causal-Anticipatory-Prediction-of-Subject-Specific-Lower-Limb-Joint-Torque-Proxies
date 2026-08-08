from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent


def find_results_root() -> Path:
    candidates = [
        ROOT,
        ROOT.parent / "电信号",
        ROOT.parent.parent / "电信号",
        ROOT.parent.parent.parent / "电信号",
    ]
    for candidate in candidates:
        if (candidate / "emg_tcn_coarse_phase_torque_80ep").exists():
            return candidate
    return ROOT


RESULTS_ROOT = find_results_root()
DEFAULT_RUN_DIR = RESULTS_ROOT / "emg_tcn_coarse_phase_torque_80ep"
JOINTS = [
    ("hip_yaw", "Hip yaw"),
    ("hip_pitch", "Hip pitch"),
    ("knee_pitch", "Knee pitch"),
    ("ankle_pitch", "Ankle pitch"),
]


def load_predictions(run_dir: Path, mode: str) -> pd.DataFrame:
    frames = []
    for split in ["train", "val", "test"]:
        path = run_dir / f"{split}_predictions.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, encoding="utf-8-sig")
        df["split"] = split
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No prediction CSV files found in {run_dir}")
    data = pd.concat(frames, ignore_index=True)
    time_col = "next_center_sample" if mode == "next" else "target_center_sample"
    data = data.sort_values(time_col).drop_duplicates(time_col, keep="first").reset_index(drop=True)
    return data


def metric_text(run_dir: Path, mode: str) -> str:
    path = run_dir / "metrics.json"
    if not path.exists():
        return ""
    metrics = json.loads(path.read_text(encoding="utf-8"))
    test = metrics.get("test", {})
    if mode == "next":
        return (
            f"Test next coarse acc: {test.get('next_coarse_accuracy', float('nan')) * 100:.2f}%\n"
            f"Test next torque MAE: {test.get('predphase_mean_next_torque_mae', float('nan')):.4f} Nm/kg"
        )
    return (
        f"Test coarse acc: {test.get('coarse_accuracy', float('nan')) * 100:.2f}%\n"
        f"Test current torque MAE: {test.get('predphase_mean_current_torque_mae', float('nan')):.4f} Nm/kg"
    )


def compute_full_timeline_stats(data: pd.DataFrame, mode: str) -> str:
    prefix_true = "next_" if mode == "next" else ""
    prefix_pred = "predphase_next_" if mode == "next" else "predphase_"
    maes = []
    cors = []
    within_005 = []
    for joint, _ in JOINTS:
        true = data[f"{prefix_true}{joint}_true"].to_numpy(float)
        pred = data[f"{prefix_pred}{joint}_pred"].to_numpy(float)
        err = np.abs(pred - true)
        maes.append(err.mean())
        within_005.append((err <= 0.05).mean())
        if np.std(true) > 1e-12 and np.std(pred) > 1e-12:
            cors.append(np.corrcoef(true, pred)[0, 1])
    return (
        f"Plotted full timeline\n"
        f"Full MAE: {np.mean(maes):.4f} Nm/kg\n"
        f"Within 0.05: {np.mean(within_005) * 100:.1f}%\n"
        f"Mean corr: {np.mean(cors):.3f}"
    )


def style_axes(ax: plt.Axes, title: str, ylabel: str | None = None) -> None:
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(True, alpha=0.25, linewidth=0.6)
    if ylabel:
        ax.set_ylabel(ylabel)


def make_stacked_plot(data: pd.DataFrame, run_dir: Path, mode: str, emg_fs: int) -> Path:
    time_col = "next_center_sample" if mode == "next" else "target_center_sample"
    prefix_true = "next_" if mode == "next" else ""
    prefix_pred = "predphase_next_" if mode == "next" else "predphase_"
    t = data[time_col].to_numpy(float) / emg_fs

    fig, axes = plt.subplots(8, 1, figsize=(18, 13), sharex=True)
    fig.suptitle(
        "Torque Timeline: True Signals Above, Predicted Signals Below",
        fontsize=15,
        fontweight="bold",
    )
    for idx, (joint, label) in enumerate(JOINTS):
        true = data[f"{prefix_true}{joint}_true"].to_numpy(float)
        pred = data[f"{prefix_pred}{joint}_pred"].to_numpy(float)
        axes[idx].plot(t, true, color="#1f77b4", linewidth=1.0)
        style_axes(axes[idx], f"True {label}", "Nm/kg")
        axes[idx + 4].plot(t, pred, color="#d62728", linewidth=1.0)
        style_axes(axes[idx + 4], f"Predicted {label}", "Nm/kg")

    axes[-1].set_xlabel("Time from EMG start (s)")
    text = metric_text(run_dir, mode) + "\n" + compute_full_timeline_stats(data, mode)
    axes[0].text(
        0.995,
        0.95,
        text,
        transform=axes[0].transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85, "edgecolor": "#999999"},
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out = run_dir / f"torque_timeline_{mode}_stacked_true_vs_pred.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def make_overlay_plot(data: pd.DataFrame, run_dir: Path, mode: str, emg_fs: int) -> Path:
    time_col = "next_center_sample" if mode == "next" else "target_center_sample"
    prefix_true = "next_" if mode == "next" else ""
    prefix_pred = "predphase_next_" if mode == "next" else "predphase_"
    t = data[time_col].to_numpy(float) / emg_fs

    fig, axes = plt.subplots(4, 1, figsize=(18, 10), sharex=True)
    fig.suptitle("Torque Overlay: True vs Predicted", fontsize=15, fontweight="bold")
    for ax, (joint, label) in zip(axes, JOINTS):
        true = data[f"{prefix_true}{joint}_true"].to_numpy(float)
        pred = data[f"{prefix_pred}{joint}_pred"].to_numpy(float)
        mae = np.abs(pred - true).mean()
        corr = np.corrcoef(true, pred)[0, 1] if np.std(true) > 1e-12 and np.std(pred) > 1e-12 else np.nan
        within = (np.abs(pred - true) <= 0.05).mean() * 100
        ax.plot(t, true, color="#1f77b4", linewidth=1.1, label="True")
        ax.plot(t, pred, color="#d62728", linewidth=0.9, alpha=0.85, label="Predicted")
        style_axes(ax, f"{label} | MAE={mae:.4f} Nm/kg, within 0.05={within:.1f}%, corr={corr:.3f}", "Nm/kg")
        ax.legend(loc="upper right", ncol=2, fontsize=9)

    axes[-1].set_xlabel("Time from EMG start (s)")
    axes[0].text(
        0.005,
        0.95,
        metric_text(run_dir, mode),
        transform=axes[0].transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85, "edgecolor": "#999999"},
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = run_dir / f"torque_timeline_{mode}_overlay_true_vs_pred.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot best TCN torque predictions on a time axis.")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--emg-fs", type=int, default=1000)
    parser.add_argument("--mode", choices=["current", "next"], default="next")
    args = parser.parse_args()

    data = load_predictions(args.run_dir, args.mode)
    stacked = make_stacked_plot(data, args.run_dir, args.mode, args.emg_fs)
    overlay = make_overlay_plot(data, args.run_dir, args.mode, args.emg_fs)
    print(f"Saved stacked plot: {stacked}")
    print(f"Saved overlay plot: {overlay}")


if __name__ == "__main__":
    main()
