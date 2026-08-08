from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from sci_common import RESULTS_ONLINE_DIR, ensure_dirs


ROOT = Path(__file__).resolve().parent
FULL_SEEDS = [2024, 2025, 2026, 2027, 2028]


def run(cmd: list[str]) -> None:
    print("RUN", " ".join(str(x) for x in cmd))
    subprocess.run(cmd, check=True, cwd=ROOT.parent)


def load_config(run_dir: Path) -> dict[str, object] | None:
    cfg = run_dir / "config.json"
    if not cfg.exists():
        return None
    return json.loads(cfg.read_text(encoding="utf-8"))


def seed_run_reusable(run_dir: Path, *, seed: int, horizon_ms: int, feature_set: str, quick: bool) -> tuple[bool, str]:
    if not (run_dir / "test_torque_metrics.csv").exists():
        return False, "missing test_torque_metrics.csv"
    cfg = load_config(run_dir)
    if cfg is None:
        return False, "missing config.json"
    expected = {
        "model": "proposed_tcn",
        "pipeline": "online_causal",
        "seed": seed,
        "horizon_ms": horizon_ms,
        "feature_set": feature_set,
    }
    for key, value in expected.items():
        if cfg.get(key) != value:
            return False, f"{key} mismatch: {cfg.get(key)} != {value}"
    if not quick and cfg.get("quick") is True:
        return False, "full seed stability cannot reuse quick=true result"
    return True, "compatible"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Online-Causal Proposed TCN seed stability.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--horizon-ms", type=int, default=100)
    parser.add_argument("--feature-set", default="emg_causal_phase")
    parser.add_argument("--seeds", nargs="+", type=int, default=[2024, 2025, 2026, 2027, 2028])
    args = parser.parse_args()
    quick = args.quick
    if not quick:
        args.seeds = FULL_SEEDS

    ensure_dirs()
    py = sys.executable
    for seed in args.seeds:
        run_dir = RESULTS_ONLINE_DIR / f"proposed_tcn_h{args.horizon_ms}_{args.feature_set}_seed{seed}"
        reusable, reason = seed_run_reusable(run_dir, seed=seed, horizon_ms=args.horizon_ms, feature_set=args.feature_set, quick=quick)
        if reusable:
            print(f"SKIP existing online seed run: {run_dir.name}")
            continue
        if run_dir.exists():
            print(f"REMOVE stale online seed run: {run_dir.name} ({reason})")
            shutil.rmtree(run_dir)
        cmd = [
            py,
            str(ROOT / "train.py"),
            "--pipeline",
            "online",
            "--model",
            "proposed_tcn",
            "--horizon-ms",
            str(args.horizon_ms),
            "--feature-set",
            args.feature_set,
            "--seed",
            str(seed),
        ]
        if quick:
            cmd.append("--quick")
        run(cmd)

    rows = []
    for seed in args.seeds:
        run_dir = RESULTS_ONLINE_DIR / f"proposed_tcn_h{args.horizon_ms}_{args.feature_set}_seed{seed}"
        metric_path = run_dir / "test_torque_metrics.csv"
        if not metric_path.exists():
            continue
        df = pd.read_csv(metric_path, encoding="utf-8-sig")
        for _, row in df.iterrows():
            for metric in ["MAE", "RMSE", "NRMSE", "R2", "Pearson_r"]:
                rows.append(
                    {
                        "model": "proposed_tcn",
                        "pipeline": "online_causal",
                        "horizon_ms": args.horizon_ms,
                        "feature_set": args.feature_set,
                        "joint": row["joint"],
                        "metric": metric,
                        "seed": seed,
                        "value": row[metric],
                    }
                )
    result = pd.DataFrame(rows)
    if not quick:
        present = sorted(int(x) for x in result["seed"].dropna().unique()) if not result.empty else []
        if present != FULL_SEEDS:
            raise RuntimeError(f"Full online seed stability requires seeds {FULL_SEEDS}, got {present}")
        quick_configs = []
        for seed in FULL_SEEDS:
            cfg = load_config(RESULTS_ONLINE_DIR / f"proposed_tcn_h{args.horizon_ms}_{args.feature_set}_seed{seed}")
            if cfg is None or cfg.get("quick") is not False:
                quick_configs.append(seed)
        if quick_configs:
            raise RuntimeError(f"Full online seed stability still has non-full seed configs: {quick_configs}")
    if not result.empty:
        summary = (
            result.groupby(["model", "pipeline", "horizon_ms", "feature_set", "joint", "metric"], as_index=False)["value"]
            .agg(["mean", "std"])
            .reset_index()
        )
        result = result.merge(summary, on=["model", "pipeline", "horizon_ms", "feature_set", "joint", "metric"], how="left")
    out = RESULTS_ONLINE_DIR / "online_seed_stability.csv"
    result.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"Saved online seed stability: {out}")


if __name__ == "__main__":
    main()
