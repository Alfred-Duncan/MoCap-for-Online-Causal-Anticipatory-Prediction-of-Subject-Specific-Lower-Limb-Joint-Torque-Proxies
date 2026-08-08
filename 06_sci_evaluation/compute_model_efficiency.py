from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

from sci_common import RESULTS_DIR, ensure_dirs
from sci_dataset import TorchWindowDataset, build_bundle
from train import build_torch_model, count_parameters, model_latency_report


CURRENT_FEATURE_SETS = {
    "raw_emg",
    "engineered_emg",
    "contact_only",
    "causal_phase_only",
    "emg_contact",
    "emg_causal_phase",
    "oracle_phase_only",
    "emg_oracle_phase",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute CPU/GPU latency for existing run directories.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--measure-cpu-latency", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    for run_dir in RESULTS_DIR.iterdir():
        cfg_path = run_dir / "config.json"
        if not cfg_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        model_name = cfg.get("model")
        feature_set = cfg.get("feature_set", "emg_causal_phase")
        if feature_set not in CURRENT_FEATURE_SETS:
            continue
        if model_name == "ridge":
            continue
        model_path = run_dir / "best_model.pt"
        if not model_path.exists():
            continue
        ns = argparse.Namespace(
            model=model_name,
            horizon_ms=cfg.get("horizon_ms", 100),
            feature_set=feature_set,
            hidden=min(int(cfg.get("hidden", 128)), 64) if args.quick else int(cfg.get("hidden", 128)),
            dropout=float(cfg.get("dropout", 0.15)),
            quick=args.quick,
            measure_cpu_latency=args.measure_cpu_latency,
        )
        bundle = build_bundle(ns.horizon_ms, feature_set=ns.feature_set)
        test_ds = TorchWindowDataset(bundle, "test", augment=False)
        window_samples = test_ds[0]["x"].shape[1]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = build_torch_model(ns.model, bundle.features.shape[0], window_samples, len(bundle.coarse_to_id), ns.hidden, ns.dropout).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        params = count_parameters(model)
        eff = model_latency_report(model, ns, bundle.features.shape[0], window_samples, len(bundle.coarse_to_id), params)
        eff.to_csv(run_dir / "model_efficiency.csv", index=False, encoding="utf-8-sig")
        print(f"updated {run_dir.name}")


if __name__ == "__main__":
    main()
