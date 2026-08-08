from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bootstrap_ci import contiguous_blocks, metric_value
from sci_common import EMG_FS, JOINT_NAMES, RESULTS_ONLINE_DIR, ensure_dirs


def main() -> None:
    parser = argparse.ArgumentParser(description="5-second block bootstrap CI for Online-Causal Proposed TCN.")
    parser.add_argument("--run-dir", type=Path, default=RESULTS_ONLINE_DIR / "proposed_tcn_h100_emg_causal_phase_seed2026")
    parser.add_argument("--repetitions", type=int, default=1000)
    parser.add_argument("--block-length-sec", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    ensure_dirs()
    pred_path = args.run_dir / "test_predictions.csv"
    cfg_path = args.run_dir / "config.json"
    if not pred_path.exists():
        raise FileNotFoundError(pred_path)
    df = pd.read_csv(pred_path, encoding="utf-8-sig")
    config = {}
    if cfg_path.exists():
        import json

        config = json.loads(cfg_path.read_text(encoding="utf-8"))
    blocks = contiguous_blocks(df["target_sample"].to_numpy(int), int(round(args.block_length_sec * EMG_FS)))
    if not blocks:
        raise RuntimeError("No bootstrap blocks available.")
    rng = np.random.default_rng(args.seed)
    rows = []
    for joint in JOINT_NAMES:
        y_all = df[f"true_{joint}"].to_numpy(float)
        p_all = df[f"pred_{joint}"].to_numpy(float)
        for metric in ["MAE", "RMSE", "R2", "Pearson_r"]:
            estimate = metric_value(y_all, p_all, metric)
            values = []
            for _ in range(args.repetitions):
                chosen = rng.integers(0, len(blocks), size=len(blocks))
                idx = np.concatenate([blocks[i] for i in chosen])
                values.append(metric_value(y_all[idx], p_all[idx], metric))
            rows.append(
                {
                    "model": config.get("model", "proposed_tcn"),
                    "pipeline": config.get("pipeline", "online_causal"),
                    "horizon_ms": config.get("horizon_ms", 100),
                    "feature_set": config.get("feature_set", "emg_causal_phase"),
                    "joint": joint,
                    "metric": metric,
                    "estimate": estimate,
                    "ci_lower": float(np.nanpercentile(values, 2.5)),
                    "ci_upper": float(np.nanpercentile(values, 97.5)),
                    "block_length_sec": args.block_length_sec,
                    "repetitions": args.repetitions,
                }
            )
    out = RESULTS_ONLINE_DIR / "online_bootstrap_ci.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"Saved online bootstrap CI: {out}")


if __name__ == "__main__":
    main()

