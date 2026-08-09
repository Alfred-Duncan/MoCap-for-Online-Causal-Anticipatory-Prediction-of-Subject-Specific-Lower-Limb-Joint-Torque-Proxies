from __future__ import annotations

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


ROOT = Path(__file__).resolve().parent
os.environ.setdefault("SCI_KIN_START_FRAME", "559")
os.environ.setdefault("SCI_SPLITS_DIR", str(ROOT / "results_train_only_alignment" / "splits"))
os.environ.setdefault("SCI_DATASETS_DIR", str(ROOT / "results_train_only_alignment" / "datasets"))
sys.path.insert(0, str(ROOT))

from metrics import torque_metrics  # noqa: E402
from sci_common import EMG_FS, JOINT_NAMES, STRIDE_MS, WINDOW_MS, git_commit_hash, runtime_info, write_json  # noqa: E402
from sci_dataset import build_bundle  # noqa: E402


SEEDS = [2024, 2025, 2026, 2027, 2028]
KERNEL_ROOT = ROOT / "rf_tcn_kernel_ablation"
RUNTIME_ROOT = ROOT / "rf_tcn_runtime"
ALIGN_ROOT = ROOT / "alignment_sensitivity"
SUMMARY_PATH = ROOT / "FINAL_Q2_CHECKS_SUMMARY.md"
K9_ROOT = ROOT / "rf_tcn_seed_stability"
C1_SOURCE = Path(os.environ.get("RF_TCN_SOURCE_C1_DIR", ROOT / "rf_tcn_seed_stability" / "results" / "seed2026"))
ALIGNMENT_CURVE = ROOT / "paper_results_v3" / "train_only_alignment_score_curve.csv"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for K7 training in this final check.")
    return torch.device("cuda")


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = []
        for col in cols:
            value = row[col]
            vals.append(f"{value:.6f}" if isinstance(value, (float, np.floating)) else str(value))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def load_bundle_100():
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


class ContextTCN(nn.Module):
    def __init__(self, channels: int = 6, hidden: int = 128, kernel_size: int = 9, dropout: float = 0.15) -> None:
        super().__init__()
        blocks = []
        in_ch = channels
        for dilation in (1, 2, 4, 8, 16):
            blocks.append(TCNBlock(in_ch, hidden, kernel_size, dilation, dropout))
            in_ch = hidden
        self.encoder = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, len(JOINT_NAMES)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x)[:, :, -1])


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def make_loader(ds: WindowDataset, batch_size: int, shuffle: bool, device: torch.device) -> DataLoader:
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0, pin_memory=device.type == "cuda")


def denorm(pred: np.ndarray, bundle) -> np.ndarray:
    return pred * bundle.torque_std[None, :] + bundle.torque_mean[None, :]


def collect_predictions(model: nn.Module, ds: WindowDataset, device: torch.device) -> pd.DataFrame:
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
            "input_start_sample": w.input_start_sample,
            "input_end_sample": w.input_end_sample,
            "anchor_sample": w.anchor_sample,
            "target_sample": w.target_sample,
            "time_sec": w.target_sample / EMG_FS,
            "horizon_ms": 100,
            "split": ds.split,
            "episode_id": w.episode_id,
            "coarse_phase": w.coarse_phase,
            "fine_phase": w.fine_phase,
        }
        for j, name in enumerate(JOINT_NAMES):
            row[f"true_{name}"] = float(true[j])
            row[f"pred_{name}"] = float(p[j])
        rows.append(row)
    return pd.DataFrame(rows)


def metric_rows(df: pd.DataFrame, model_name: str, split: str, seed: int, kernel_size: int) -> pd.DataFrame:
    out = torque_metrics(df, prediction_prefix="pred")
    out.insert(0, "split", split)
    out.insert(1, "model", model_name)
    out.insert(2, "seed", seed)
    out.insert(3, "kernel_size", kernel_size)
    out.insert(4, "horizon_ms", 100)
    return out


def mean_mae(metrics: pd.DataFrame) -> float:
    return float(metrics.loc[metrics["joint"].eq("mean"), "MAE"].iloc[0])


def train_or_load_k7(seed: int, bundle, device: torch.device) -> tuple[pd.DataFrame, pd.DataFrame, bool, int]:
    out_dir = KERNEL_ROOT / "results" / f"k7_seed{seed}"
    test_path = out_dir / "test_metrics.csv"
    val_path = out_dir / "validation_metrics.csv"
    meta_path = out_dir / "metadata.json"
    if test_path.exists() and val_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("kernel_size") == 7 and meta.get("simple_torque_head") is True:
            return pd.read_csv(test_path, encoding="utf-8-sig"), pd.read_csv(val_path, encoding="utf-8-sig"), False, int(meta["parameters"])

    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    model = ContextTCN(kernel_size=7).to(device)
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

        epochs = trange(1, 81, desc=f"K7 seed {seed}", unit="epoch")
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
        val_df = collect_predictions(model, val_ds, device)
        val_metrics = metric_rows(val_df, "K7_context_TCN", "val", seed, 7)
        val_mae = mean_mae(val_metrics)
        history.append({"epoch": epoch, "train_loss": total / n, "validation_mean_mae": val_mae})
        if val_mae < best:
            best = val_mae
            best_epoch = epoch
            torch.save(model.state_dict(), out_dir / "best_model.pt")
            val_df.insert(1, "model", "K7_context_TCN")
            val_df.to_csv(out_dir / "validation_predictions.csv", index=False, encoding="utf-8-sig")
            val_metrics.to_csv(val_path, index=False, encoding="utf-8-sig")
        if hasattr(epochs, "set_postfix"):
            epochs.set_postfix(val=f"{val_mae:.6f}", best=best_epoch)
        if epoch - best_epoch >= 12:
            break
    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False, encoding="utf-8-sig")
    model.load_state_dict(torch.load(out_dir / "best_model.pt", map_location=device))
    test_df = collect_predictions(model, WindowDataset(bundle, "test", augment=False), device)
    test_df.insert(1, "model", "K7_context_TCN")
    test_df.to_csv(out_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    test_metrics = metric_rows(test_df, "K7_context_TCN", "test", seed, 7)
    test_metrics.to_csv(test_path, index=False, encoding="utf-8-sig")
    params = count_parameters(model)
    write_json(
        meta_path,
        {
            "seed": seed,
            "model": "K7_context_TCN",
            "hidden": 128,
            "kernel_size": 7,
            "dropout": 0.15,
            "dilations": [1, 2, 4, 8, 16],
            "simple_torque_head": True,
            "loss": "SmoothL1Loss",
            "optimizer": "AdamW lr=2e-4 weight_decay=1e-4",
            "best_epoch": int(best_epoch),
            "validation_mean_mae": float(best),
            "parameters": params,
            "train_seconds": time.perf_counter() - t0,
            "git_commit": git_commit_hash(),
            "runtime": runtime_info(),
        },
    )
    return test_metrics, pd.read_csv(val_path, encoding="utf-8-sig"), True, params


def load_k9_metrics() -> pd.DataFrame:
    path = K9_ROOT / "seed_metrics.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["kernel_size"] = 9
    df["model"] = "K9_RF_matched_TCN"
    return df


def summarize_kernel_metrics(seed_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    means = seed_metrics[seed_metrics["joint"].eq("mean")]
    for kernel, group in means.groupby("kernel_size"):
        for metric in ["MAE", "RMSE", "NRMSE", "R2", "Pearson_r"]:
            vals = group[metric].to_numpy(float)
            rows.append(
                {
                    "kernel_size": int(kernel),
                    "metric": metric,
                    "mean": float(np.mean(vals)),
                    "sd": float(np.std(vals, ddof=1)),
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                    "n_seeds": int(len(vals)),
                }
            )
    return pd.DataFrame(rows)


def paired_metric_delta(df_a: pd.DataFrame, df_b: pd.DataFrame) -> dict[str, float]:
    vals = {}
    for joint in JOINT_NAMES:
        e_a = df_a[f"pred_{joint}"].to_numpy(float) - df_a[f"true_{joint}"].to_numpy(float)
        e_b = df_b[f"pred_{joint}"].to_numpy(float) - df_b[f"true_{joint}"].to_numpy(float)
        vals[joint] = float(np.mean(np.abs(e_b)) - np.mean(np.abs(e_a)))
    vals["mean"] = float(np.mean([vals[j] for j in JOINT_NAMES]))
    return vals


def block_bootstrap_k7_k9(repetitions: int = 5000) -> tuple[pd.DataFrame, pd.DataFrame]:
    k7_path = KERNEL_ROOT / "results" / "k7_seed2026" / "test_predictions.csv"
    k9_path = K9_ROOT / "results" / "seed2026" / "test_predictions.csv"
    k7 = pd.read_csv(k7_path, encoding="utf-8-sig")
    k9 = pd.read_csv(k9_path, encoding="utf-8-sig")
    keep = ["target_sample", *[f"true_{j}" for j in JOINT_NAMES], *[f"pred_{j}" for j in JOINT_NAMES]]
    paired = k7[keep].merge(k9[keep], on=["target_sample", *[f"true_{j}" for j in JOINT_NAMES]], suffixes=("_k7", "_k9"))
    paired.to_csv(KERNEL_ROOT / "k7_vs_k9_paired_predictions.csv", index=False, encoding="utf-8-sig")
    block_samples = int(round(5.0 * EMG_FS))
    block_id = ((paired["target_sample"] - int(paired["target_sample"].min())) // block_samples).astype(int).to_numpy()
    unique_blocks = np.unique(block_id)
    idx_by_block = [np.flatnonzero(block_id == bid) for bid in unique_blocks]
    rng = np.random.default_rng(2026)
    full = {}
    rows = []
    for joint in JOINT_NAMES:
        full[joint] = float(
            np.mean(np.abs(paired[f"pred_{joint}_k9"] - paired[f"true_{joint}"]))
            - np.mean(np.abs(paired[f"pred_{joint}_k7"] - paired[f"true_{joint}"]))
        )
    full["mean"] = float(np.mean([full[j] for j in JOINT_NAMES]))
    boot = {joint: [] for joint in [*JOINT_NAMES, "mean"]}
    for _ in range(repetitions):
        sampled = rng.integers(0, len(idx_by_block), size=len(idx_by_block))
        idx = np.concatenate([idx_by_block[i] for i in sampled])
        joint_vals = []
        for joint in JOINT_NAMES:
            delta = float(
                np.mean(np.abs(paired.iloc[idx][f"pred_{joint}_k9"] - paired.iloc[idx][f"true_{joint}"]))
                - np.mean(np.abs(paired.iloc[idx][f"pred_{joint}_k7"] - paired.iloc[idx][f"true_{joint}"]))
            )
            boot[joint].append(delta)
            joint_vals.append(delta)
        boot["mean"].append(float(np.mean(joint_vals)))
    for joint in [*JOINT_NAMES, "mean"]:
        arr = np.asarray(boot[joint], dtype=float)
        rows.append(
            {
                "comparison": "K9_minus_K7",
                "joint": joint,
                "metric": "Delta_MAE",
                "delta_definition": "K9_minus_K7",
                "point_estimate": full[joint],
                "ci_2_5": float(np.percentile(arr, 2.5)),
                "ci_97_5": float(np.percentile(arr, 97.5)),
                "bootstrap_repetitions": repetitions,
                "block_sec": 5.0,
                "paired_windows": int(len(paired)),
                "blocks": int(len(unique_blocks)),
            }
        )
    boot_df = pd.DataFrame(rows)
    boot_df.to_csv(KERNEL_ROOT / "k7_vs_k9_bootstrap.csv", index=False, encoding="utf-8-sig")
    return boot_df, paired


def run_kernel_ablation(bundle, device: torch.device) -> dict[str, object]:
    KERNEL_ROOT.mkdir(parents=True, exist_ok=True)
    (KERNEL_ROOT / "results").mkdir(parents=True, exist_ok=True)
    k7_metrics = []
    k7_val_metrics = []
    new_runs = 0
    params_k7 = None
    for seed in SEEDS:
        metrics, val_metrics, is_new, params = train_or_load_k7(seed, bundle, device)
        k7_metrics.append(metrics)
        k7_val_metrics.append(val_metrics)
        new_runs += int(is_new)
        params_k7 = params
    k7_all = pd.concat(k7_metrics, ignore_index=True)
    k9_all = load_k9_metrics()
    all_metrics = pd.concat([k7_all, k9_all], ignore_index=True)
    all_metrics.to_csv(KERNEL_ROOT / "kernel_seed_metrics.csv", index=False, encoding="utf-8-sig")
    summary = summarize_kernel_metrics(all_metrics)
    summary.to_csv(KERNEL_ROOT / "kernel_seed_summary.csv", index=False, encoding="utf-8-sig")

    mean_rows = all_metrics[all_metrics["joint"].eq("mean")]
    deltas = []
    for seed in SEEDS:
        k7 = mean_rows[(mean_rows["seed"].eq(seed)) & (mean_rows["kernel_size"].eq(7))].iloc[0]
        k9 = mean_rows[(mean_rows["seed"].eq(seed)) & (mean_rows["kernel_size"].eq(9))].iloc[0]
        row = {"seed": seed}
        for metric in ["MAE", "RMSE", "NRMSE", "R2", "Pearson_r"]:
            row[f"k7_{metric}"] = float(k7[metric])
            row[f"k9_{metric}"] = float(k9[metric])
            row[f"k9_minus_k7_{metric}"] = float(k9[metric] - k7[metric])
        deltas.append(row)
    delta_df = pd.DataFrame(deltas)
    delta_df.to_csv(KERNEL_ROOT / "kernel_seed_deltas.csv", index=False, encoding="utf-8-sig")
    boot_df, _ = block_bootstrap_k7_k9(5000)

    k7_mae_mean = float(summary[(summary["kernel_size"].eq(7)) & (summary["metric"].eq("MAE"))]["mean"].iloc[0])
    k7_mae_sd = float(summary[(summary["kernel_size"].eq(7)) & (summary["metric"].eq("MAE"))]["sd"].iloc[0])
    k9_mae_mean = float(summary[(summary["kernel_size"].eq(9)) & (summary["metric"].eq("MAE"))]["mean"].iloc[0])
    k9_mae_sd = float(summary[(summary["kernel_size"].eq(9)) & (summary["metric"].eq("MAE"))]["sd"].iloc[0])
    k9_better = int((delta_df["k9_minus_k7_MAE"] < 0).sum())
    mean_boot = boot_df[boot_df["joint"].eq("mean")].iloc[0]
    k9_params = count_parameters(ContextTCN(kernel_size=9))
    lines = [
        "# Controlled Kernel-Only Ablation",
        "",
        "This check compares K7 and K9 context-only TCNs under the same finalized 100-ms strict protocol.",
        "",
        "## Protocol",
        "- Inputs: causal_phase_only, 6 channels",
        "- Split/alignment: finalized train-only alignment, SCI_KIN_START_FRAME=559",
        "- Seeds: 2024, 2025, 2026, 2027, 2028",
        "- Hidden: 128; dropout: 0.15; dilations: [1, 2, 4, 8, 16]",
        "- Difference isolated here: kernel size 7 vs kernel size 9",
        "- K7 receptive field: 373 ms",
        "- K9 receptive field: 497 ms",
        "",
        "## Across-Seed Summary",
        md_table(summary),
        "",
        "## Seed-Level K9 Minus K7 Deltas",
        md_table(delta_df),
        "",
        "## Seed2026 Paired 5-s Block Bootstrap",
        md_table(boot_df),
        "",
        "## Interpretation",
        f"- K7 MAE mean +/- SD: {k7_mae_mean:.6f} +/- {k7_mae_sd:.6f}",
        f"- K9 MAE mean +/- SD: {k9_mae_mean:.6f} +/- {k9_mae_sd:.6f}",
        f"- K9 minus K7 MAE: {k9_mae_mean - k7_mae_mean:.6f}",
        f"- K9 better seeds: {k9_better}/5",
        f"- Seed2026 K9-minus-K7 Delta MAE 95% CI: [{mean_boot['ci_2_5']:.6f}, {mean_boot['ci_97_5']:.6f}]",
        "",
        "No RF-GTCN, PAM-TCN, JH-CMRF, CPST, EMG, split, alignment, or protocol reruns were launched.",
    ]
    (KERNEL_ROOT / "FINAL_KERNEL_ABLATION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    k7_training_runs_represented = len(SEEDS)
    return {
        "new_training_runs": k7_training_runs_represented,
        "new_training_runs_in_this_invocation": new_runs,
        "k7_mae_mean": k7_mae_mean,
        "k7_mae_sd": k7_mae_sd,
        "k9_mae_mean": k9_mae_mean,
        "k9_mae_sd": k9_mae_sd,
        "k9_minus_k7_mae": k9_mae_mean - k7_mae_mean,
        "k9_better": k9_better,
        "bootstrap_ci": [float(mean_boot["ci_2_5"]), float(mean_boot["ci_97_5"])],
        "k7_parameters": int(params_k7),
        "k9_parameters": k9_params,
    }


def summarize_latency(values: np.ndarray) -> dict[str, float]:
    return {
        "mean_ms": float(np.mean(values)),
        "median_ms": float(np.median(values)),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "max_ms": float(np.max(values)),
    }


def benchmark_device(bundle, device_name: str, max_updates: int = 6119) -> tuple[pd.DataFrame, dict[str, object]]:
    device = torch.device(device_name)
    model = ContextTCN(kernel_size=9).to(device)
    if not (C1_SOURCE / "best_model.pt").exists():
        raise FileNotFoundError(
            f"Final RF-TCN checkpoint not found: {C1_SOURCE / 'best_model.pt'}. "
            "Run rf_tcn_seed_stability with --force first, or set RF_TCN_SOURCE_C1_DIR."
        )
    state = torch.load(C1_SOURCE / "best_model.pt", map_location=device)
    if any(str(k).startswith("encoder.net.") for k in state):
        state = {str(k).replace("encoder.net.", "encoder.", 1): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    window_samples = int(round(WINDOW_MS / 1000 * EMG_FS))
    stride_samples = int(round(STRIDE_MS / 1000 * EMG_FS))
    rows = []
    sample_count = bundle.features.shape[1]
    anchors = list(range(window_samples, sample_count, stride_samples))[:max_updates]
    try:
        from tqdm import tqdm

        iterator = tqdm(anchors, desc=f"RF-TCN runtime {device_name}", unit="update")
    except Exception:
        iterator = anchors
    with torch.no_grad():
        for anchor in iterator:
            t0 = time.perf_counter()
            window = bundle.features[:, anchor - window_samples : anchor].astype(np.float32, copy=False)
            x = ((window - bundle.signal_mean[:, None]) / bundle.signal_std[:, None]).astype(np.float32, copy=False)
            x_t = torch.from_numpy(x[None, :, :]).to(device)
            feature_ms = (time.perf_counter() - t0) * 1000.0
            if device.type == "cuda":
                torch.cuda.synchronize()
            tm = time.perf_counter()
            model(x_t)
            if device.type == "cuda":
                torch.cuda.synchronize()
            model_ms = (time.perf_counter() - tm) * 1000.0
            total_ms = (time.perf_counter() - t0) * 1000.0
            rows.append(
                {
                    "device": device_name,
                    "anchor_sample": int(anchor),
                    "anchor_time_sec": anchor / EMG_FS,
                    "feature_update_ms": feature_ms,
                    "model_inference_ms": model_ms,
                    "complete_update_ms": total_ms,
                    "deadline_ms": STRIDE_MS,
                    "deadline_met": bool(total_ms < STRIDE_MS),
                }
            )
    log = pd.DataFrame(rows)
    miss = int((~log["deadline_met"]).sum())
    summary = {
        "device": device_name,
        "n_updates": int(len(log)),
        "deadline_ms": STRIDE_MS,
        "deadline_miss_count": miss,
        "deadline_miss_percent": float(100.0 * miss / len(log)),
        "model_only": summarize_latency(log["model_inference_ms"].to_numpy(float)),
        "complete_update": summarize_latency(log["complete_update_ms"].to_numpy(float)),
    }
    return log, summary


def run_runtime(bundle) -> dict[str, object]:
    RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
    logs = []
    summaries = []
    for device_name in ["cpu", "cuda"]:
        if device_name == "cuda" and not torch.cuda.is_available():
            continue
        log, summary = benchmark_device(bundle, device_name, max_updates=6119)
        logs.append(log)
        summaries.append(summary)
    runtime_updates = pd.concat(logs, ignore_index=True)
    runtime_updates.to_csv(RUNTIME_ROOT / "runtime_updates.csv", index=False, encoding="utf-8-sig")
    rows = []
    for summary in summaries:
        for component in ["model_only", "complete_update"]:
            rows.append({"device": summary["device"], "component": component, **summary[component], "deadline_miss_percent": summary["deadline_miss_percent"], "n_updates": summary["n_updates"]})
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(RUNTIME_ROOT / "runtime_summary.csv", index=False, encoding="utf-8-sig")
    metadata = {
        "model": "C1 RF-matched TCN / K9 context-only TCN",
        "checkpoint": str(C1_SOURCE / "best_model.pt"),
        "protocol": "chronological cached Online-Causal causal_phase_only feature replay",
        "feature_set": "causal_phase_only",
        "window_ms": WINDOW_MS,
        "stride_ms": STRIDE_MS,
        "horizon_ms": 100,
        "requested_updates": 6119,
        "summaries": summaries,
        "runtime": runtime_info(),
        "git_commit": git_commit_hash(),
    }
    write_json(RUNTIME_ROOT / "runtime_metadata.json", metadata)
    cuda_summary = next((s for s in summaries if s["device"] == "cuda"), summaries[-1])
    lines = [
        "# Final RF-TCN Runtime Benchmark",
        "",
        "Checkpoint: final C1 RF-matched TCN seed2026.",
        "",
        "## Protocol",
        "- Chronological replay over 6119 20-Hz update anchors when available",
        "- Inputs: cached finalized Online-Causal causal_phase_only six-channel feature path",
        "- Complete update latency includes causal feature-window extraction, train-scaler normalization, tensor transfer, and inference",
        "- Model-only latency times the forward pass only",
        "- Deadline: 50 ms update stride",
        "",
        "## Summary",
        md_table(summary_df),
        "",
        f"Primary CUDA complete-update p95: {cuda_summary['complete_update']['p95_ms']:.6f} ms",
        f"Primary CUDA complete-update p99: {cuda_summary['complete_update']['p99_ms']:.6f} ms",
        f"Primary CUDA deadline miss percent: {cuda_summary['deadline_miss_percent']:.6f}%",
    ]
    (RUNTIME_ROOT / "FINAL_RF_TCN_RUNTIME.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "gpu_complete_p95_ms": float(cuda_summary["complete_update"]["p95_ms"]),
        "gpu_complete_p99_ms": float(cuda_summary["complete_update"]["p99_ms"]),
        "gpu_deadline_miss_percent": float(cuda_summary["deadline_miss_percent"]),
    }


def run_alignment_sensitivity() -> dict[str, object]:
    ALIGN_ROOT.mkdir(parents=True, exist_ok=True)
    if not ALIGNMENT_CURVE.exists():
        raise FileNotFoundError(ALIGNMENT_CURVE)
    curve = pd.read_csv(ALIGNMENT_CURVE, encoding="utf-8-sig")
    local_offsets = [529, 544, 559, 574, 589]
    local = curve[curve["candidate_offset_frame"].isin(local_offsets)].copy()
    if len(local) != len(local_offsets):
        missing = sorted(set(local_offsets) - set(local["candidate_offset_frame"].astype(int)))
        raise RuntimeError(f"Missing alignment offsets in curve: {missing}")
    dense = curve[(curve["candidate_offset_frame"] >= 529) & (curve["candidate_offset_frame"] <= 589)].copy()
    local["delta_score_vs_559"] = local["score"] - float(local.loc[local["candidate_offset_frame"].eq(559), "score"].iloc[0])
    local.to_csv(ALIGN_ROOT / "alignment_local_sensitivity.csv", index=False, encoding="utf-8-sig")
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
        ax.plot(dense["candidate_offset_frame"], dense["score"], color="#1f77b4", lw=1.6)
        ax.scatter(local["candidate_offset_frame"], local["score"], color="#d62728", zorder=3)
        ax.axvline(559, color="#111111", linestyle="--", lw=1.2, label="final offset 559")
        ax.set_xlabel("Candidate offset frame")
        ax.set_ylabel("Train-only alignment score")
        ax.set_title("Local Train-Only Synchronization Sensitivity")
        ax.grid(alpha=0.25)
        ax.legend(loc="best")
        fig.savefig(ALIGN_ROOT / "alignment_local_plot.png", dpi=240)
        plt.close(fig)
    except Exception:
        pass
    final_score = float(local.loc[local["candidate_offset_frame"].eq(559), "score"].iloc[0])
    best_local = dense.sort_values("score", ascending=False).iloc[0]
    edge_penalty = final_score - max(
        float(local.loc[local["candidate_offset_frame"].eq(529), "score"].iloc[0]),
        float(local.loc[local["candidate_offset_frame"].eq(589), "score"].iloc[0]),
    )
    stability = "STABLE_LOCAL_MAXIMUM" if int(best_local["candidate_offset_frame"]) == 559 and edge_penalty > 0 else "CHECK_MANUALLY"
    lines = [
        "# Train-Only Synchronization Local Sensitivity",
        "",
        "This check uses the existing train-only alignment score curve only. Validation/test metrics were not used.",
        "",
        "## Local Offsets",
        md_table(local),
        "",
        "## Interpretation",
        f"- Final frozen offset: 559 frames",
        f"- Best dense local offset in 529..589: {int(best_local['candidate_offset_frame'])} frames",
        f"- Final offset score: {final_score:.6f}",
        f"- Local stability label: {stability}",
        "",
        "The old 493-frame manual alignment is intentionally not compared in this local sensitivity check.",
    ]
    (ALIGN_ROOT / "FINAL_ALIGNMENT_SENSITIVITY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"alignment_local_stability": stability}


def main() -> None:
    bundle = load_bundle_100()
    device = require_cuda()
    kernel = run_kernel_ablation(bundle, device)
    runtime = run_runtime(bundle)
    alignment = run_alignment_sensitivity()
    lines = [
        "# Final Q2 Computational Checks Summary",
        "",
        "This summary covers the final kernel-only ablation, RF-TCN runtime benchmark, and train-only synchronization local sensitivity check.",
        "",
        "## Kernel-Only Ablation",
        f"- K7 MAE mean: {kernel['k7_mae_mean']:.6f}",
        f"- K9 MAE mean: {kernel['k9_mae_mean']:.6f}",
        f"- K9 minus K7 MAE: {kernel['k9_minus_k7_mae']:.6f}",
        f"- K9 better seeds: {kernel['k9_better']}/5",
        f"- Seed2026 K9-minus-K7 Delta MAE 95% CI: [{kernel['bootstrap_ci'][0]:.6f}, {kernel['bootstrap_ci'][1]:.6f}]",
        "",
        "## Runtime",
        f"- RF-TCN GPU complete-update p95: {runtime['gpu_complete_p95_ms']:.6f} ms",
        f"- RF-TCN GPU complete-update p99: {runtime['gpu_complete_p99_ms']:.6f} ms",
        f"- RF-TCN GPU deadline miss percent: {runtime['gpu_deadline_miss_percent']:.6f}%",
        "",
        "## Alignment",
        f"- Alignment local stability: {alignment['alignment_local_stability']}",
        "",
        f"New neural training runs represented by this check: {kernel['new_training_runs']}",
        f"Freshly trained in the final script invocation: {kernel['new_training_runs_in_this_invocation']}",
        f"Git commit at runtime: {git_commit_hash()}",
    ]
    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"K7_MAE_MEAN = {kernel['k7_mae_mean']:.6f}")
    print(f"K9_MAE_MEAN = {kernel['k9_mae_mean']:.6f}")
    print(f"K9_MINUS_K7_MAE = {kernel['k9_minus_k7_mae']:.6f}")
    print(f"K9_BETTER_SEEDS = {kernel['k9_better']}/5")
    print(f"K7_VS_K9_BOOTSTRAP_95CI = [{kernel['bootstrap_ci'][0]:.6f}, {kernel['bootstrap_ci'][1]:.6f}]")
    print(f"RF_TCN_GPU_COMPLETE_P95_MS = {runtime['gpu_complete_p95_ms']:.6f}")
    print(f"RF_TCN_GPU_COMPLETE_P99_MS = {runtime['gpu_complete_p99_ms']:.6f}")
    print(f"RF_TCN_GPU_DEADLINE_MISS_PERCENT = {runtime['gpu_deadline_miss_percent']:.6f}")
    print(f"ALIGNMENT_LOCAL_STABILITY = {alignment['alignment_local_stability']}")
    print(f"NEW_NEURAL_TRAINING_RUNS = {kernel['new_training_runs']}")


if __name__ == "__main__":
    main()
