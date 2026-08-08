from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from metrics import per_activity_metrics, phase_metrics, torque_metrics
from models import CausalTransformerRegressor, MLPRegressor, PhaseConditionedTCN, RecurrentRegressor, StandardTCN
from sci_common import FIGURES_DIR, JOINT_NAMES, RESULTS_DIR, RESULTS_ONLINE_DIR, SEED, SPLITS_DIR, git_commit_hash, runtime_info, sha256_file, write_json
from sci_dataset import TorchWindowDataset, build_bundle, prediction_rows, windows_to_frame


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_epoch(model, loader, optimizer, device, phase_weight: float, torque_weight: float) -> dict[str, float]:
    model.train(optimizer is not None)
    total_loss = 0.0
    total_phase = 0.0
    total_torque = 0.0
    total = 0
    ce = nn.CrossEntropyLoss()
    huber = nn.SmoothL1Loss()
    for batch in loader:
        x = batch["x"].to(device)
        y = batch["torque"].to(device)
        phase = batch["phase"].to(device)
        with torch.set_grad_enabled(optimizer is not None):
            out = model(x, oracle_phase=phase)
            if "phase_logits" in out and phase_weight > 0:
                phase_loss = ce(out["phase_logits"], phase)
            else:
                phase_loss = torch.zeros((), dtype=y.dtype, device=device)
            torque_loss = huber(out["pred_torque"], y)
            loss = phase_weight * phase_loss + torque_weight * torque_loss
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        n = x.size(0)
        total += n
        total_loss += float(loss.detach().cpu()) * n
        total_phase += float(phase_loss.detach().cpu()) * n
        total_torque += float(torque_loss.detach().cpu()) * n
    return {"loss": total_loss / total, "phase_loss": total_phase / total, "torque_loss": total_torque / total}


def collect(model, loader, dataset: TorchWindowDataset, device, torque_mean: np.ndarray, torque_std: np.ndarray):
    model.eval()
    pred = []
    oracle = []
    true_phase = []
    pred_phase = []
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            phase = batch["phase"].to(device)
            out = model(x, oracle_phase=phase)
            p = out["pred_torque"].detach().cpu().numpy() * torque_std + torque_mean
            op = out.get("oracle_torque", out["pred_torque"]).detach().cpu().numpy() * torque_std + torque_mean
            pred.append(p)
            oracle.append(op)
            true_phase.append(phase.detach().cpu().numpy())
            if "phase_logits" in out:
                pred_phase.append(out["phase_logits"].argmax(dim=1).detach().cpu().numpy())
            else:
                pred_phase.append(np.full(x.size(0), -1, dtype=np.int64))
    return (
        np.concatenate(pred, axis=0),
        np.concatenate(oracle, axis=0),
        np.concatenate(true_phase, axis=0),
        np.concatenate(pred_phase, axis=0),
    )


def plot_test_overlay(pred_df: pd.DataFrame, out_path: Path, max_points: int = 600) -> None:
    import matplotlib.pyplot as plt

    data = pred_df.sort_values("target_sample").head(max_points)
    fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
    for ax, name, title in zip(axes, JOINT_NAMES, ["Hip yaw", "Hip pitch", "Knee pitch", "Ankle pitch"]):
        ax.plot(data["time_sec"], data[f"true_{name}"], label="Torque proxy", linewidth=1.2)
        ax.plot(data["time_sec"], data[f"pred_{name}"], label="Predicted", linewidth=1.0)
        ax.set_ylabel("Nm/kg")
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
    axes[-1].set_xlabel("Time (s)")
    axes[0].legend(loc="upper right")
    fig.suptitle("Strict Test Set Torque Proxy Prediction")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def measure_latency(model, channels: int, window_samples: int, device: torch.device, n_phase: int, reps: int = 50) -> float:
    model.eval()
    x = torch.randn(1, channels, window_samples, device=device)
    phase = torch.zeros(1, dtype=torch.long, device=device)
    with torch.no_grad():
        for _ in range(5):
            model(x, oracle_phase=phase)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            model(x, oracle_phase=phase)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / reps


def model_latency_report(model, args, channels: int, window_samples: int, n_phase: int, params: int) -> pd.DataFrame:
    reps = 20 if args.quick else 100
    active_device = next(model.parameters()).device
    gpu_latency = np.nan
    cpu_latency = np.nan
    if active_device.type == "cuda":
        gpu_latency = measure_latency(model, channels, window_samples, active_device, n_phase, reps=reps)
        if getattr(args, "measure_cpu_latency", False):
            cpu_model = build_torch_model(args.model, channels, window_samples, n_phase, args.hidden, args.dropout).to(torch.device("cpu"))
            cpu_model.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
            cpu_latency = measure_latency(cpu_model, channels, window_samples, torch.device("cpu"), n_phase, reps=max(5, reps // 2))
    else:
        cpu_latency = measure_latency(model, channels, window_samples, active_device, n_phase, reps=reps)
    return pd.DataFrame(
        [
            {
                "model": args.model,
                "horizon_ms": args.horizon_ms,
                "feature_set": args.feature_set,
                "parameters": params,
                "model_size_mb": params * 4 / (1024 * 1024),
                "device": str(active_device),
                "cpu_latency_ms": cpu_latency,
                "gpu_latency_ms": gpu_latency,
                "latency_reps": reps,
            }
        ]
    )


def build_torch_model(name: str, channels: int, window_samples: int, n_phase: int, hidden: int, dropout: float) -> torch.nn.Module:
    if name == "proposed_tcn":
        return PhaseConditionedTCN(channels=channels, n_phase=n_phase, hidden=hidden, dropout=dropout)
    if name == "mlp":
        return MLPRegressor(channels=channels, window_samples=window_samples, hidden=hidden, dropout=dropout)
    if name == "lstm":
        return RecurrentRegressor(channels=channels, hidden=hidden, dropout=dropout, kind="lstm")
    if name == "gru":
        return RecurrentRegressor(channels=channels, hidden=hidden, dropout=dropout, kind="gru")
    if name == "tcn":
        return StandardTCN(channels=channels, hidden=hidden, dropout=dropout)
    if name == "transformer":
        return CausalTransformerRegressor(channels=channels, hidden=hidden, dropout=dropout)
    raise ValueError(f"Unsupported torch model: {name}")


def numpy_design(bundle, windows):
    rows = []
    y = []
    phases = []
    for w in windows:
        x = bundle.features[:, w.input_start_sample : w.input_end_sample].astype(np.float32)
        x = (x - bundle.signal_mean[:, None]) / bundle.signal_std[:, None]
        rows.append(x.reshape(-1))
        target = bundle.torque[w.target_sample].astype(np.float32)
        y.append((target - bundle.torque_mean) / bundle.torque_std)
        phases.append(bundle.coarse_to_id.get(w.coarse_phase, -1))
    return np.asarray(rows, dtype=np.float32), np.asarray(y, dtype=np.float32), np.asarray(phases, dtype=np.int64)


def write_eval_outputs(args, out_dir: Path, bundle, datasets, predictions: dict[str, np.ndarray], pred_phase: dict[str, np.ndarray] | None = None) -> None:
    id_to_phase = {idx: name for name, idx in bundle.coarse_to_id.items()}
    reports = {}
    phase_reports = {}
    for split, ds in datasets.items():
        pred = predictions[split]
        pred_df = prediction_rows(bundle, ds.windows, pred, pred)
        true_phase = np.asarray([bundle.coarse_to_id.get(w.coarse_phase, -1) for w in ds.windows], dtype=np.int64)
        phase_pred = pred_phase[split] if pred_phase is not None else np.full(len(ds.windows), -1, dtype=np.int64)
        pred_df["true_phase_id"] = true_phase
        pred_df["pred_phase_id"] = phase_pred
        pred_df["pred_phase"] = [id_to_phase.get(int(x), "not_predicted") for x in phase_pred]
        pred_name = "validation_predictions.csv" if split == "val" else f"{split}_predictions.csv"
        pred_df.to_csv(out_dir / pred_name, index=False, encoding="utf-8-sig")
        tm = torque_metrics(pred_df, prediction_prefix="pred")
        tm.insert(0, "split", split)
        tm.insert(1, "model", args.model)
        tm.insert(2, "horizon_ms", args.horizon_ms)
        tm.insert(3, "feature_set", args.feature_set)
        tm.to_csv(out_dir / f"{split}_torque_metrics.csv", index=False, encoding="utf-8-sig")
        reports[split] = tm.to_dict(orient="records")
        if split == "test":
            if pred_phase is not None:
                pm = phase_metrics(true_phase, phase_pred, [id_to_phase[i] for i in range(len(id_to_phase))], out_dir)
                pm.insert(0, "split", split)
                pm.to_csv(out_dir / f"{split}_phase_classification_metrics.csv", index=False, encoding="utf-8-sig")
                phase_reports[split] = pm.to_dict(orient="records")
            per_activity_metrics(pred_df).to_csv(out_dir / "per_activity_torque_metrics.csv", index=False, encoding="utf-8-sig")
            fig_root = RESULTS_ONLINE_DIR / "figures" if getattr(args, "pipeline", "") in {"online", "online_causal"} else FIGURES_DIR
            fig_path = fig_root / f"test_torque_prediction_overlay_h{args.horizon_ms}.png"
            if args.model == "proposed_tcn" and args.feature_set == "emg_causal_phase":
                plot_test_overlay(pred_df, fig_path)
    write_json(out_dir / "metrics.json", {"torque_metrics": reports, "phase_metrics": phase_reports})


def train_ridge(args, out_dir: Path, bundle, datasets) -> None:
    from sklearn.linear_model import Ridge

    x_train, y_train, _ = numpy_design(bundle, datasets["train"].windows)
    model = Ridge(alpha=1.0, random_state=args.seed)
    t0 = time.perf_counter()
    model.fit(x_train, y_train)
    train_seconds = time.perf_counter() - t0
    predictions = {}
    for split, ds in datasets.items():
        x, _, _ = numpy_design(bundle, ds.windows)
        pred_norm = model.predict(x)
        predictions[split] = pred_norm * bundle.torque_std + bundle.torque_mean
    pd.DataFrame([{"epoch": 0, "train_seconds": train_seconds}]).to_csv(out_dir / "training_history.csv", index=False, encoding="utf-8-sig")
    write_eval_outputs(args, out_dir, bundle, datasets, predictions)
    params = int(model.coef_.size + model.intercept_.size)
    x_one = x_train[:1]
    reps = 20 if args.quick else 100
    t0 = time.perf_counter()
    for _ in range(reps):
        model.predict(x_one)
    latency = (time.perf_counter() - t0) * 1000.0 / reps
    pd.DataFrame(
        [
            {
                "model": args.model,
                "horizon_ms": args.horizon_ms,
                "feature_set": args.feature_set,
                "parameters": params,
                "model_size_mb": params * 8 / (1024 * 1024),
                "cpu_latency_ms": latency,
                "gpu_latency_ms": np.nan,
                "latency_reps": reps,
            }
        ]
    ).to_csv(out_dir / "model_efficiency.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train leakage-safe SCI models.")
    parser.add_argument("--model", default="proposed_tcn", choices=["ridge", "mlp", "lstm", "gru", "tcn", "transformer", "proposed_tcn"])
    parser.add_argument(
        "--feature-set",
        default="emg_causal_phase",
        choices=[
            "raw_emg",
            "engineered_emg",
            "contact_only",
            "causal_phase_only",
            "emg_contact",
            "emg_causal_phase",
            "oracle_phase_only",
            "emg_oracle_phase",
            "phase_only",
            "emg_full",
            "emg_no_bilateral",
            "emg_no_slope",
        ],
    )
    parser.add_argument("--horizon-ms", type=int, default=100)
    parser.add_argument("--pipeline", default="offline_reference", choices=["offline_reference", "offline", "online_causal", "online"])
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--phase-loss-weight", type=float, default=0.25)
    parser.add_argument("--torque-loss-weight", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--measure-cpu-latency", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    if args.quick:
        args.epochs = min(args.epochs, 3)
        args.hidden = min(args.hidden, 64)
        args.patience = min(args.patience, 3)
    result_root = RESULTS_ONLINE_DIR if args.pipeline in {"online", "online_causal"} else RESULTS_DIR
    out_dir = args.output_dir or (result_root / f"{args.model}_h{args.horizon_ms}_{args.feature_set}_seed{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = build_bundle(args.horizon_ms, feature_set=args.feature_set, pipeline=args.pipeline)
    windows_df = windows_to_frame(bundle.windows)
    windows_df.to_csv(out_dir / "causal_windows.csv", index=False, encoding="utf-8-sig")
    config = vars(args).copy()
    config["output_dir"] = str(out_dir)
    config["feature_count"] = len(bundle.feature_names)
    config["feature_names"] = bundle.feature_names
    config["pipeline"] = bundle.pipeline
    config["preprocessing_meta"] = bundle.preprocessing_meta
    config["torque_proxy_label"] = "physics-derived joint torque proxy"
    config["split_manifest_hash"] = sha256_file(SPLITS_DIR / "split_manifest.csv")
    write_json(out_dir / "config.json", config)

    datasets = {
        "train": TorchWindowDataset(bundle, "train", augment=True),
        "val": TorchWindowDataset(bundle, "val", augment=False),
        "test": TorchWindowDataset(bundle, "test", augment=False),
    }
    if any(len(ds) == 0 for ds in datasets.values()):
        raise RuntimeError({k: len(v) for k, v in datasets.items()})
    if args.model == "ridge":
        train_ridge(args, out_dir, bundle, datasets)
        reproducibility = {
            "seed": args.seed,
            "git_commit_hash": git_commit_hash(),
            "runtime": runtime_info(),
            "model": args.model,
            "input_features": bundle.feature_names,
            "pipeline": bundle.pipeline,
            "preprocessing_meta": bundle.preprocessing_meta,
            "window_length_ms": 500,
            "stride_ms": 50,
            "prediction_horizon_ms": args.horizon_ms,
            "split_manifest_hash": sha256_file(SPLITS_DIR / "split_manifest.csv"),
            "test_set_used_for_early_stopping": False,
        }
        write_json(out_dir / "reproducibility_manifest.json", reproducibility)
        print(f"Saved strict SCI run to: {out_dir}")
        return
    loaders = {
        split: DataLoader(ds, batch_size=args.batch_size, shuffle=(split == "train"), num_workers=0)
        for split, ds in datasets.items()
    }
    eval_loaders = {split: DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0) for split, ds in datasets.items()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    window_samples = datasets["test"][0]["x"].shape[1]
    model = build_torch_model(args.model, bundle.features.shape[0], window_samples, len(bundle.coarse_to_id), args.hidden, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_val = float("inf")
    best_epoch = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        tr = train_epoch(model, loaders["train"], optimizer, device, args.phase_loss_weight, args.torque_loss_weight)
        va = train_epoch(model, loaders["val"], None, device, args.phase_loss_weight, args.torque_loss_weight)
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in tr.items()}, **{f"val_{k}": v for k, v in va.items()}}
        history.append(row)
        if va["torque_loss"] < best_val:
            best_val = va["torque_loss"]
            best_epoch = epoch
            torch.save(model.state_dict(), out_dir / "best_model.pt")
        if epoch - best_epoch >= args.patience:
            break
        print(f"epoch {epoch:03d} train_loss={tr['loss']:.4f} val_torque_loss={va['torque_loss']:.4f}")
    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False, encoding="utf-8-sig")

    model.load_state_dict(torch.load(out_dir / "best_model.pt", map_location=device))
    id_to_phase = {idx: name for name, idx in bundle.coarse_to_id.items()}
    reports = {}
    phase_reports = {}
    for split, loader in eval_loaders.items():
        pred, oracle, true_phase, pred_phase = collect(model, loader, datasets[split], device, bundle.torque_mean, bundle.torque_std)
        pred_df = prediction_rows(bundle, datasets[split].windows, pred, oracle)
        pred_df["true_phase_id"] = true_phase
        pred_df["pred_phase_id"] = pred_phase
        pred_df["pred_phase"] = [id_to_phase.get(int(x), "unknown") for x in pred_phase]
        pred_name = "validation_predictions.csv" if split == "val" else f"{split}_predictions.csv"
        pred_df.to_csv(out_dir / pred_name, index=False, encoding="utf-8-sig")
        tm = torque_metrics(pred_df, prediction_prefix="pred")
        tm.insert(0, "split", split)
        tm.insert(1, "model", args.model)
        tm.insert(2, "horizon_ms", args.horizon_ms)
        tm.insert(3, "feature_set", args.feature_set)
        tm.to_csv(out_dir / f"{split}_torque_metrics.csv", index=False, encoding="utf-8-sig")
        reports[split] = tm.to_dict(orient="records")
        if args.model == "proposed_tcn":
            pm = phase_metrics(true_phase, pred_phase, [id_to_phase[i] for i in range(len(id_to_phase))], out_dir if split == "test" else out_dir / split)
            pm.insert(0, "split", split)
            pm.to_csv(out_dir / f"{split}_phase_classification_metrics.csv", index=False, encoding="utf-8-sig")
            phase_reports[split] = pm.to_dict(orient="records")
        if split == "test":
            per_activity_metrics(pred_df).to_csv(out_dir / "per_activity_torque_metrics.csv", index=False, encoding="utf-8-sig")
            fig_root = RESULTS_ONLINE_DIR / "figures" if args.pipeline in {"online", "online_causal"} else FIGURES_DIR
            fig_path = fig_root / f"test_torque_prediction_overlay_h{args.horizon_ms}.png"
            plot_test_overlay(pred_df, fig_path)

    metrics_payload = {"torque_metrics": reports, "phase_metrics": phase_reports, "best_epoch": best_epoch}
    write_json(out_dir / "metrics.json", metrics_payload)
    params = count_parameters(model)
    efficiency = model_latency_report(model, args, bundle.features.shape[0], datasets["test"][0]["x"].shape[1], len(bundle.coarse_to_id), params)
    efficiency.to_csv(out_dir / "model_efficiency.csv", index=False, encoding="utf-8-sig")
    reproducibility = {
        "seed": args.seed,
        "git_commit_hash": git_commit_hash(),
        "runtime": runtime_info(),
        "model_parameters": params,
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "epochs_requested": args.epochs,
        "best_epoch": best_epoch,
        "early_stopping_patience": args.patience,
        "input_features": bundle.feature_names,
        "pipeline": bundle.pipeline,
        "preprocessing_meta": bundle.preprocessing_meta,
        "window_length_ms": 500,
        "stride_ms": 50,
        "prediction_horizon_ms": args.horizon_ms,
        "split_manifest_hash": sha256_file(SPLITS_DIR / "split_manifest.csv"),
        "test_set_used_for_early_stopping": False,
    }
    write_json(out_dir / "reproducibility_manifest.json", reproducibility)
    print(f"Saved strict SCI run to: {out_dir}")


if __name__ == "__main__":
    main()
