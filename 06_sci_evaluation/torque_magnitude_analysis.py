from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sci_common import FIGURES_DIR, JOINT_NAMES, RESULTS_DIR, ensure_dirs


def error_stats(group: pd.DataFrame, joint: str) -> dict[str, float]:
    y = group[f"true_{joint}"].to_numpy(float)
    p = group[f"pred_{joint}"].to_numpy(float)
    err = p - y
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err * err)))}


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze error by absolute torque proxy magnitude.")
    parser.add_argument("--run-dir", type=Path, default=RESULTS_DIR / "proposed_tcn_h100_emg_causal_phase_seed2026")
    args = parser.parse_args()

    ensure_dirs()
    pred_path = args.run_dir / "test_predictions.csv"
    if not pred_path.exists():
        raise FileNotFoundError(pred_path)
    df = pd.read_csv(pred_path, encoding="utf-8-sig")
    rows = []
    for joint in JOINT_NAMES:
        mag = df[f"true_{joint}"].abs()
        q = pd.qcut(mag.rank(method="first"), 4, labels=["Q1_low", "Q2", "Q3", "Q4_high"])
        tmp = df.copy()
        tmp["magnitude_bin"] = q.astype(str)
        for name, group in tmp.groupby("magnitude_bin", sort=True):
            stats = error_stats(group, joint)
            rows.append({"joint": joint, "magnitude_bin": name, "n_windows": len(group), **stats})
        threshold = float(np.nanpercentile(mag, 90))
        top = df[mag >= threshold]
        stats = error_stats(top, joint)
        rows.append({"joint": joint, "magnitude_bin": "top_10_percent", "n_windows": len(top), **stats})
    out = RESULTS_DIR / "torque_magnitude_error_analysis.csv"
    result = pd.DataFrame(rows)
    result.to_csv(out, index=False, encoding="utf-8-sig")
    try:
        import matplotlib.pyplot as plt

        plot = result[result["magnitude_bin"].str.startswith("Q")].copy()
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for joint, group in plot.groupby("joint"):
            group = group.sort_values("magnitude_bin")
            ax.plot(group["magnitude_bin"], group["MAE"], marker="o", label=joint.replace("_", " "))
        ax.set_xlabel("Absolute torque proxy magnitude quartile")
        ax.set_ylabel("MAE")
        ax.set_title("Error vs Torque Proxy Magnitude")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "error_vs_torque_magnitude.png", dpi=300)
        plt.close(fig)
    except Exception:
        pass
    print(f"Saved torque magnitude analysis: {out}")


if __name__ == "__main__":
    main()
