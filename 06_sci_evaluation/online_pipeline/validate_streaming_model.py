from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sci_common import JOINT_NAMES, RESULTS_ONLINE_DIR, write_json
from sci_dataset import build_bundle
from train import build_torch_model
from online_pipeline.streaming_replay import replay_online_stream


def predict_windows(model: torch.nn.Module, windows, features: np.ndarray, bundle, device: torch.device, batch_size: int = 128) -> np.ndarray:
    preds = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            chunk = windows[start : start + batch_size]
            x = np.stack(
                [
                    ((features[:, w.input_start_sample : w.input_end_sample] - bundle.signal_mean[:, None]) / bundle.signal_std[:, None]).astype(np.float32)
                    for w in chunk
                ],
                axis=0,
            )
            phase = np.asarray([bundle.coarse_to_id.get(w.coarse_phase, 0) for w in chunk], dtype=np.int64)
            out = model(torch.from_numpy(x).to(device), oracle_phase=torch.from_numpy(phase).to(device))
            pred = out["pred_torque"].detach().cpu().numpy() * bundle.torque_std + bundle.torque_mean
            preds.append(pred)
    return np.concatenate(preds, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate actual trained checkpoint equivalence between batch and streaming inputs.")
    parser.add_argument("--run-dir", type=Path, default=RESULTS_ONLINE_DIR / "proposed_tcn_h100_emg_causal_phase_seed2026")
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    cfg_path = args.run_dir / "config.json"
    ckpt_path = args.run_dir / "best_model.pt"
    if not cfg_path.exists():
        raise FileNotFoundError(cfg_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    horizon = int(config.get("horizon_ms", 100))
    feature_set = str(config.get("feature_set", "emg_causal_phase"))
    bundle = build_bundle(horizon, feature_set=feature_set, pipeline="online")
    test_windows = bundle.split_windows("test")
    if not test_windows:
        raise RuntimeError("No strict test windows available for model equivalence.")
    replay = replay_online_stream(sample_count=bundle.features.shape[1], feature_set=feature_set)
    if replay.feature_names != bundle.feature_names:
        raise RuntimeError({"feature_order_mismatch": True, "batch": bundle.feature_names, "streaming": replay.feature_names})

    window_samples = test_windows[0].input_end_sample - test_windows[0].input_start_sample
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model = build_torch_model(
        str(config.get("model", "proposed_tcn")),
        bundle.features.shape[0],
        window_samples,
        len(bundle.coarse_to_id),
        int(config.get("hidden", 64)),
        float(config.get("dropout", 0.15)),
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))

    batch_pred = predict_windows(model, test_windows, bundle.features, bundle, device)
    streaming_pred = predict_windows(model, test_windows, replay.features, bundle, device)
    diff = np.abs(batch_pred - streaming_pred)
    report = {
        "checkpoint_path": str(ckpt_path),
        "config_path": str(cfg_path),
        "model": config.get("model", "proposed_tcn"),
        "horizon_ms": horizon,
        "feature_set": feature_set,
        "device": str(device),
        "n_predictions_compared": int(len(test_windows)),
        "prediction_match": bool(float(np.max(diff)) <= args.tolerance),
        "tolerance": args.tolerance,
        "prediction_max_abs_difference": float(np.max(diff)),
        "prediction_mean_abs_difference": float(np.mean(diff)),
        "per_joint_max_abs_difference": {name: float(np.max(diff[:, i])) for i, name in enumerate(JOINT_NAMES)},
        "anchors_compared": {
            "source": "strict TEST windows from SciDatasetBundle",
            "first_anchor_sample": int(test_windows[0].anchor_sample),
            "last_anchor_sample": int(test_windows[-1].anchor_sample),
        },
        "normalization": "train-only signal_mean/signal_std from SciDatasetBundle; no online/test/window z-score",
    }
    write_json(RESULTS_ONLINE_DIR / "streaming_model_equivalence.json", report)
    if not report["prediction_match"]:
        raise RuntimeError(f"Streaming model equivalence failed: max diff={report['prediction_max_abs_difference']}")
    print("STREAMING MODEL EQUIVALENCE PASSED")


if __name__ == "__main__":
    main()
