from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sci_common import RESULTS_DIR, RESULTS_ONLINE_DIR, ensure_dirs, write_json


def load_config(run_dir: Path) -> dict[str, object] | None:
    cfg = run_dir / "config.json"
    if not cfg.exists():
        return None
    return json.loads(cfg.read_text(encoding="utf-8"))


def train_offline_full(run_dir: Path, model: str, horizon_ms: int, feature_set: str, seed: int) -> None:
    if run_dir.exists():
        shutil.rmtree(run_dir)
    cmd = [
        sys.executable,
        str(ROOT / "train.py"),
        "--model",
        model,
        "--horizon-ms",
        str(horizon_ms),
        "--feature-set",
        feature_set,
        "--seed",
        str(seed),
    ]
    print("RUN", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT.parent)


def ensure_comparison_inputs(
    model: str,
    horizon_ms: int,
    feature_set: str,
    seed: int,
    quick: bool,
) -> tuple[Path, Path, dict[str, object], dict[str, object]]:
    run_name = f"{model}_h{horizon_ms}_{feature_set}_seed{seed}"
    offline_dir = RESULTS_DIR / run_name
    online_dir = RESULTS_ONLINE_DIR / run_name
    offline_cfg = load_config(offline_dir)
    online_cfg = load_config(online_dir)
    if offline_cfg is None:
        if quick:
            raise RuntimeError(f"Missing offline comparison config: {offline_dir / 'config.json'}")
        train_offline_full(offline_dir, model, horizon_ms, feature_set, seed)
        offline_cfg = load_config(offline_dir)
    if online_cfg is None:
        raise RuntimeError(f"Missing online comparison config: {online_dir / 'config.json'}")
    if not quick and offline_cfg and offline_cfg.get("quick") is True:
        train_offline_full(offline_dir, model, horizon_ms, feature_set, seed)
        offline_cfg = load_config(offline_dir)
    if offline_cfg is None or online_cfg is None:
        raise RuntimeError("Comparison configs could not be loaded after preparation.")
    if not quick and online_cfg.get("quick") is True:
        raise RuntimeError(f"Online comparison run is quick=true; full comparison requires retrained online full: {online_dir}")
    keys = ["model", "seed", "hidden", "epochs", "patience", "feature_set", "horizon_ms", "split_manifest_hash"]
    mismatches = []
    for key in keys:
        if offline_cfg.get(key) != online_cfg.get(key):
            mismatches.append({"key": key, "offline": offline_cfg.get(key), "online": online_cfg.get(key)})
    if not quick and mismatches:
        write_json(RESULTS_ONLINE_DIR / "offline_online_comparison_status.json", {"config_match": False, "mismatches": mismatches})
        raise RuntimeError(f"Offline/Online full comparison config mismatch: {mismatches}")
    return offline_dir, online_dir, offline_cfg, online_cfg


def read_metrics(root: Path, run_name: str, pipeline: str) -> pd.DataFrame:
    path = root / run_name / "test_torque_metrics.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.insert(0, "pipeline", pipeline)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Offline-Reference and Online-Causal results.")
    parser.add_argument("--model", default="proposed_tcn")
    parser.add_argument("--feature-set", default="emg_causal_phase")
    parser.add_argument("--horizon-ms", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    quick = args.quick or not args.full

    ensure_dirs()
    run_name = f"{args.model}_h{args.horizon_ms}_{args.feature_set}_seed{args.seed}"
    offline_dir, online_dir, offline_cfg, online_cfg = ensure_comparison_inputs(
        args.model,
        args.horizon_ms,
        args.feature_set,
        args.seed,
        quick=quick,
    )
    offline = read_metrics(RESULTS_DIR, run_name, "Offline-Reference")
    online = read_metrics(RESULTS_ONLINE_DIR, run_name, "Online-Causal")
    if offline.empty or online.empty:
        missing = {
            "offline_exists": not offline.empty,
            "online_exists": not online.empty,
            "run_name": run_name,
        }
        write_json(RESULTS_ONLINE_DIR / "offline_online_comparison_status.json", missing)
        raise RuntimeError(f"Missing comparison inputs: {missing}")
    combined = pd.concat([offline, online], ignore_index=True)
    rows = []
    for joint in sorted(set(combined["joint"])):
        off = offline[offline["joint"] == joint].iloc[0]
        on = online[online["joint"] == joint].iloc[0]
        row = {"joint": joint}
        for metric in ["MAE", "RMSE", "NRMSE", "R2", "Pearson_r"]:
            off_v = float(off[metric])
            on_v = float(on[metric])
            row[f"offline_{metric}"] = off_v
            row[f"online_{metric}"] = on_v
            row[f"absolute_degradation_{metric}"] = on_v - off_v
            row[f"relative_degradation_percent_{metric}"] = 100.0 * (on_v - off_v) / off_v if abs(off_v) > 1e-12 else float("nan")
        rows.append(row)
    degradation = pd.DataFrame(rows)
    combined.to_csv(RESULTS_ONLINE_DIR / "offline_online_comparison_long.csv", index=False, encoding="utf-8-sig")
    degradation.to_csv(RESULTS_ONLINE_DIR / "offline_online_comparison.csv", index=False, encoding="utf-8-sig")
    write_json(
        RESULTS_ONLINE_DIR / "offline_online_comparison_status.json",
        {
            "config_match": True,
            "quick": quick,
            "offline_run_dir": str(offline_dir),
            "online_run_dir": str(online_dir),
            "checked_keys": ["model", "seed", "hidden", "epochs", "patience", "feature_set", "horizon_ms", "split_manifest_hash"],
            "offline_quick": offline_cfg.get("quick"),
            "online_quick": online_cfg.get("quick"),
        },
    )
    print(f"Saved {RESULTS_ONLINE_DIR / 'offline_online_comparison.csv'}")


if __name__ == "__main__":
    main()
