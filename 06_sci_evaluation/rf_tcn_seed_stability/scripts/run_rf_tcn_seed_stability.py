from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("SCI_KIN_START_FRAME", "559")
os.environ.setdefault("SCI_SPLITS_DIR", str(ROOT / "results_train_only_alignment" / "splits"))
os.environ.setdefault("SCI_DATASETS_DIR", str(ROOT / "results_train_only_alignment" / "datasets"))
os.environ.setdefault("SCI_RESULTS_DIR", str(OUT_ROOT / "results"))
os.environ.setdefault("SCI_RESULTS_ONLINE_DIR", str(OUT_ROOT / "results"))
os.environ.setdefault("SCI_TABLES_DIR", str(OUT_ROOT))
sys.path.insert(0, str(ROOT))

from metrics import torque_metrics  # noqa: E402
from sci_common import JOINT_NAMES, git_commit_hash, runtime_info, write_json  # noqa: E402
from sci_dataset import build_bundle  # noqa: E402


SEEDS = [2024, 2025, 2026, 2027, 2028]
C1_SOURCE_DIR = Path(os.environ.get("RF_TCN_SOURCE_C1_DIR", ROOT / "cpst_fast_v1" / "results" / "context_microsearch" / "C1"))
BASELINE_DIR = ROOT / "results_train_only_alignment" / "results_online" / "proposed_tcn_h100_causal_phase_only_seed2026"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def choose_device(name: str) -> torch.device:
    if name == "auto":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available; pass --device cpu only for explicit CPU smoke tests.")
        return torch.device("cuda")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(name)


def load_bundle():
    if int(os.environ.get("SCI_KIN_START_FRAME", "0")) != 559:
        raise RuntimeError("SCI_KIN_START_FRAME must remain frozen at 559.")
    return build_bundle(
        100,
        feature_set="causal_phase_only",
        split_manifest_path=ROOT / "results_train_only_alignment" / "splits" / "split_manifest.csv",
        pipeline="online",
    )


class WindowDataset(Dataset):
    def __init__(self, bundle, split: str, augment: bool = False) -> None:
        self.bundle = bundle
        self.windows = bundle.split_windows(split)
        self.split = split
        self.augment = augment

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int):
        w = self.windows[idx]
        x = self.bundle.features[:, w.input_start_sample : w.input_end_sample].astype(np.float32)
        x = (x - self.bundle.signal_mean[:, None]) / self.bundle.signal_std[:, None]
        if self.augment:
            x = x * np.random.uniform(0.98, 1.02, size=(x.shape[0], 1)).astype(np.float32)
        y = self.bundle.torque[w.target_sample].astype(np.float32)
        y_norm = (y - self.bundle.torque_mean) / self.bundle.torque_std
        return {"x": torch.from_numpy(x), "y": torch.from_numpy(y_norm.astype(np.float32))}


class CausalConv1d(nn.Module):
    def __init__(self, channels: int, hidden: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels, hidden, kernel_size, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(nn.functional.pad(x, (self.pad, 0)))


class TCNBlock(nn.Module):
    def __init__(self, channels: int, hidden: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(channels, hidden, kernel_size, dilation)
        self.conv2 = CausalConv1d(hidden, hidden, kernel_size, dilation)
        self.skip = nn.Conv1d(channels, hidden, 1) if channels != hidden else nn.Identity()
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        y = self.drop(self.act(self.conv1(x)))
        y = self.drop(self.act(self.conv2(y)))
        return y + residual


class TCNEncoder(nn.Module):
    def __init__(self, channels: int, hidden: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        blocks = []
        in_ch = channels
        for dilation in (1, 2, 4, 8, 16):
            blocks.append(TCNBlock(in_ch, hidden, kernel_size, dilation, dropout))
            in_ch = hidden
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)[:, :, -1]


class ContextTCN(nn.Module):
    def __init__(self, channels: int = 6, hidden: int = 128, kernel_size: int = 9, dropout: float = 0.15) -> None:
        super().__init__()
        self.encoder = TCNEncoder(channels, hidden, kernel_size, dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, len(JOINT_NAMES)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def denorm(pred: np.ndarray, bundle) -> np.ndarray:
    return pred * bundle.torque_std[None, :] + bundle.torque_mean[None, :]


def make_loader(ds: WindowDataset, batch_size: int, shuffle: bool, device: torch.device) -> DataLoader:
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0, pin_memory=device.type == "cuda")


def collect(model: nn.Module, ds: WindowDataset, device: torch.device) -> pd.DataFrame:
    model.eval()
    preds = []
    with torch.no_grad():
        for batch in make_loader(ds, 128, False, device):
            preds.append(denorm(model(batch["x"].to(device)).detach().cpu().numpy(), ds.bundle))
    pred = np.concatenate(preds, axis=0)
    rows = []
    for w, p in zip(ds.windows, pred):
        true = ds.bundle.torque[w.target_sample]
        row = {
            "split": ds.split,
            "anchor_sample": w.anchor_sample,
            "target_sample": w.target_sample,
            "horizon_ms": 100,
            "coarse_phase": w.coarse_phase,
        }
        for j, name in enumerate(JOINT_NAMES):
            row[f"true_{name}"] = float(true[j])
            row[f"pred_{name}"] = float(p[j])
        rows.append(row)
    return pd.DataFrame(rows)


def metric_rows(df: pd.DataFrame, model: str, split: str, seed: int) -> pd.DataFrame:
    out = torque_metrics(df, prediction_prefix="pred")
    out.insert(0, "split", split)
    out.insert(1, "model", model)
    out.insert(2, "seed", seed)
    out.insert(3, "horizon_ms", 100)
    return out


def mean_metric(metrics: pd.DataFrame, metric: str) -> float:
    return float(metrics[metrics["joint"] == "mean"].iloc[0][metric])


def run_existing_seed_2026(bundle, device: torch.device) -> dict[str, object]:
    if not (C1_SOURCE_DIR / "best_model.pt").exists():
        raise FileNotFoundError(C1_SOURCE_DIR / "best_model.pt")
    out_dir = OUT_ROOT / "results" / "seed2026"
    out_dir.mkdir(parents=True, exist_ok=True)
    model = ContextTCN().to(device)
    model.load_state_dict(torch.load(C1_SOURCE_DIR / "best_model.pt", map_location=device))
    test_df = collect(model, WindowDataset(bundle, "test", augment=False), device)
    test_df.insert(1, "model", "C1_RF_matched_TCN")
    test_df.to_csv(out_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    metrics = metric_rows(test_df, "C1_RF_matched_TCN", "test", 2026)
    metrics.to_csv(out_dir / "test_metrics.csv", index=False, encoding="utf-8-sig")
    return {"seed": 2026, "new_training_run": False, "parameters": count_parameters(model), "best_epoch": 39, "metrics": metrics}


def train_seed(seed: int, bundle, device: torch.device, force: bool) -> dict[str, object]:
    out_dir = OUT_ROOT / "results" / f"seed{seed}"
    metrics_path = out_dir / "test_metrics.csv"
    if metrics_path.exists() and not force:
        metrics = pd.read_csv(metrics_path, encoding="utf-8-sig")
        meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
        return {"seed": seed, "new_training_run": False, "parameters": meta["parameters"], "best_epoch": meta["best_epoch"], "metrics": metrics}

    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    model = ContextTCN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()
    train_ds = WindowDataset(bundle, "train", augment=True)
    val_ds = WindowDataset(bundle, "val", augment=False)
    train_loader = make_loader(train_ds, 128, True, device)
    best = float("inf")
    best_epoch = 0
    history = []
    t0 = time.perf_counter()
    try:
        from tqdm import trange

        epochs = trange(1, 81, desc=f"C1 seed {seed}", unit="epoch")
    except Exception:
        epochs = range(1, 81)
    for epoch in epochs:
        model.train()
        total = 0.0
        n = 0
        for batch in train_loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach().cpu()) * x.size(0)
            n += x.size(0)
        val_df = collect(model, val_ds, device)
        val_metrics = metric_rows(val_df.assign(model="C1_RF_matched_TCN"), "C1_RF_matched_TCN", "val", seed)
        val_mae = mean_metric(val_metrics, "MAE")
        history.append({"epoch": epoch, "train_loss": total / n, "validation_mean_mae": val_mae})
        if val_mae < best:
            best = val_mae
            best_epoch = epoch
            torch.save(model.state_dict(), out_dir / "best_model.pt")
            val_df.insert(1, "model", "C1_RF_matched_TCN")
            val_df.to_csv(out_dir / "validation_predictions.csv", index=False, encoding="utf-8-sig")
            val_metrics.to_csv(out_dir / "validation_metrics.csv", index=False, encoding="utf-8-sig")
        if hasattr(epochs, "set_postfix"):
            epochs.set_postfix(val=f"{val_mae:.6f}", best=best_epoch)
        if epoch - best_epoch >= 12:
            break
    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False, encoding="utf-8-sig")
    model.load_state_dict(torch.load(out_dir / "best_model.pt", map_location=device))
    test_df = collect(model, WindowDataset(bundle, "test", augment=False), device)
    test_df.insert(1, "model", "C1_RF_matched_TCN")
    test_df.to_csv(out_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    test_metrics = metric_rows(test_df, "C1_RF_matched_TCN", "test", seed)
    test_metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    payload = {
        "seed": seed,
        "model": "C1_RF_matched_TCN",
        "hidden": 128,
        "kernel_size": 9,
        "dropout": 0.15,
        "dilations": [1, 2, 4, 8, 16],
        "parameters": count_parameters(model),
        "best_epoch": int(best_epoch),
        "validation_mean_mae": float(best),
        "train_seconds": time.perf_counter() - t0,
        "new_training_run": True,
    }
    write_json(out_dir / "metadata.json", payload)
    return {"seed": seed, "new_training_run": True, "parameters": payload["parameters"], "best_epoch": best_epoch, "metrics": test_metrics}


def maybe_baseline_deltas(seed_metrics: pd.DataFrame) -> pd.DataFrame | None:
    # Exact matched original causal_phase_only baseline exists only for seed 2026 in this repository.
    baseline_paths = {
        2026: BASELINE_DIR / "test_torque_metrics.csv",
    }
    if set(baseline_paths) != set(SEEDS):
        return None
    rows = []
    for seed, path in baseline_paths.items():
        baseline = pd.read_csv(path, encoding="utf-8-sig")
        b = baseline[baseline["joint"] == "mean"].iloc[0]
        c = seed_metrics[(seed_metrics["seed"] == seed) & (seed_metrics["joint"] == "mean")].iloc[0]
        rows.append({"seed": seed, "baseline_MAE": float(b["MAE"]), "c1_MAE": float(c["MAE"]), "delta_MAE_c1_minus_baseline": float(c["MAE"] - b["MAE"])})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "results").mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    bundle = load_bundle()

    outputs = []
    new_runs = 0
    for seed in SEEDS:
        if seed == 2026 and (C1_SOURCE_DIR / "best_model.pt").exists() and not args.force:
            result = run_existing_seed_2026(bundle, device)
        else:
            result = train_seed(seed, bundle, device, args.force)
        new_runs += int(bool(result["new_training_run"]))
        metrics = result["metrics"].copy()
        outputs.append(metrics)
    seed_metrics = pd.concat(outputs, ignore_index=True)
    seed_metrics.to_csv(OUT_ROOT / "seed_metrics.csv", index=False, encoding="utf-8-sig")

    mean_rows = seed_metrics[seed_metrics["joint"] == "mean"].copy()
    summary_rows = []
    for metric in ["MAE", "RMSE", "NRMSE", "R2", "Pearson_r"]:
        vals = mean_rows[metric].to_numpy(float)
        summary_rows.append({"metric": metric, "mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)), "min": float(np.min(vals)), "max": float(np.max(vals)), "n_seeds": len(vals)})
    seed_summary = pd.DataFrame(summary_rows)
    seed_summary.to_csv(OUT_ROOT / "seed_summary.csv", index=False, encoding="utf-8-sig")

    deltas = maybe_baseline_deltas(seed_metrics)
    seeds_better_text = "NA"
    if deltas is not None:
        deltas.to_csv(OUT_ROOT / "matched_baseline_deltas.csv", index=False, encoding="utf-8-sig")
        seeds_better_text = f"{int((deltas['delta_MAE_c1_minus_baseline'] < 0).sum())}/5"

    mae_mean = float(seed_summary[seed_summary["metric"] == "MAE"].iloc[0]["mean"])
    mae_sd = float(seed_summary[seed_summary["metric"] == "MAE"].iloc[0]["sd"])
    r2_mean = float(seed_summary[seed_summary["metric"] == "R2"].iloc[0]["mean"])
    lines = [
        "# C1 RF-Matched TCN Final 5-Seed Stability",
        "",
        "Final model: C1 RF-matched TCN only. Seeds: 2024, 2025, 2026, 2027, 2028.",
        "Seed 2026 reused the existing C1 checkpoint/results; only missing seeds were trained.",
        "",
        "## Protocol",
        "- 100-ms horizon",
        "- finalized strict test split, 1564 anchors",
        "- causal_phase_only inputs",
        "- frozen train-only alignment, SCI_KIN_START_FRAME=559",
        "- hidden=128, kernel=9, dropout=0.15, dilations=[1,2,4,8,16]",
        "",
        "## Per-Seed Strict-Test Mean Metrics",
        mean_rows[["seed", "MAE", "RMSE", "NRMSE", "R2", "Pearson_r", "n_windows"]].to_markdown(index=False),
        "",
        "## Across-Seed Summary",
        seed_summary.to_markdown(index=False),
        "",
        "## Matched Original Context Baseline",
    ]
    if deltas is None:
        lines.append("Exact matched original causal_phase_only baseline results for all five seeds were not found. Baseline was not retrained, so matched_baseline_deltas.csv was not generated.")
    else:
        lines.append(deltas.to_markdown(index=False))
    lines += [
        "",
        "## Run Accounting",
        f"New neural training runs: {new_runs}",
        "Reused seed 2026 C1 checkpoint: YES",
        "No RF-GTCN, PAM-TCN, JH-CMRF, CPST, EMG, or architecture benchmark reruns were launched.",
        f"Git commit at runtime: {git_commit_hash()}",
    ]
    (OUT_ROOT / "FINAL_SEED_STABILITY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(
        OUT_ROOT / "run_metadata.json",
        {
            "seeds": SEEDS,
            "new_training_runs": new_runs,
            "seed_2026_reused": True,
            "runtime": runtime_info(),
            "git_commit": git_commit_hash(),
        },
    )
    print(f"C1_MAE_MEAN = {mae_mean:.6f}")
    print(f"C1_MAE_SD = {mae_sd:.6f}")
    print(f"C1_R2_MEAN = {r2_mean:.6f}")
    print(f"SEEDS_BETTER_THAN_BASELINE = {seeds_better_text}")
    print(f"NEW_TRAINING_RUNS = {new_runs}")


if __name__ == "__main__":
    main()
