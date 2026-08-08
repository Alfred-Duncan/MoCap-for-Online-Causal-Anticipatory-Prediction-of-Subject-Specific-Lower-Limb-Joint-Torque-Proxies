from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from sci_common import RESULTS_DIR, ensure_dirs


ROOT = Path(__file__).resolve().parent


def run(cmd: list[str]) -> None:
    print("RUN", " ".join(str(x) for x in cmd))
    subprocess.run(cmd, check=True, cwd=ROOT.parent)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Proposed TCN seed-stability experiments.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--horizon-ms", type=int, default=100)
    parser.add_argument("--feature-set", default="emg_causal_phase")
    parser.add_argument("--seeds", nargs="+", type=int, default=[2024, 2025, 2026, 2027, 2028])
    args = parser.parse_args()

    ensure_dirs()
    py = sys.executable
    for seed in args.seeds:
        cmd = [
            py,
            str(ROOT / "train.py"),
            "--model",
            "proposed_tcn",
            "--horizon-ms",
            str(args.horizon_ms),
            "--feature-set",
            args.feature_set,
            "--seed",
            str(seed),
        ]
        if args.quick:
            cmd.append("--quick")
        run(cmd)
    rows = []
    for seed in args.seeds:
        run_dir = RESULTS_DIR / f"proposed_tcn_h{args.horizon_ms}_{args.feature_set}_seed{seed}"
        metric_path = run_dir / "test_torque_metrics.csv"
        if not metric_path.exists():
            continue
        df = pd.read_csv(metric_path, encoding="utf-8-sig")
        for _, row in df.iterrows():
            for metric in ["MAE", "RMSE", "NRMSE", "R2", "Pearson_r"]:
                rows.append(
                    {
                        "model": "proposed_tcn",
                        "horizon_ms": args.horizon_ms,
                        "feature_set": args.feature_set,
                        "joint": row["joint"],
                        "metric": metric,
                        "seed": seed,
                        "value": row[metric],
                    }
                )
    result = pd.DataFrame(rows)
    if not result.empty:
        summary = (
            result.groupby(["model", "horizon_ms", "feature_set", "joint", "metric"], as_index=False)["value"]
            .agg(["mean", "std"])
            .reset_index()
        )
        result = result.merge(summary, on=["model", "horizon_ms", "feature_set", "joint", "metric"], how="left")
    out = RESULTS_DIR / "seed_stability_results.csv"
    result.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"Saved seed stability: {out}")


if __name__ == "__main__":
    main()
