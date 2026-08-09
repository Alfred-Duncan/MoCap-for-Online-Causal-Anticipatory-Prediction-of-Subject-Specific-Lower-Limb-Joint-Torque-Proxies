from __future__ import annotations

import json
import os
import platform
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
os.environ.setdefault("SCI_KIN_START_FRAME", "559")
os.environ.setdefault("SCI_SPLITS_DIR", str(ROOT / "results_train_only_alignment" / "splits"))
os.environ.setdefault("SCI_DATASETS_DIR", str(ROOT / "results_train_only_alignment" / "datasets"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sci_common import EMG_FS, JOINT_NAMES, STRIDE_MS, WINDOW_MS, git_commit_hash, runtime_info, write_json  # noqa: E402
from sci_dataset import build_bundle  # noqa: E402
from online_pipeline.online_emg import load_raw_pcm_channels  # noqa: E402
from online_pipeline.streaming_features import StreamingOnlineFeatureProcessor  # noqa: E402


OUT_ROOT = ROOT / "rf_tcn_runtime_final"
C1_CHECKPOINT = Path(os.environ.get("RF_TCN_CHECKPOINT", ROOT / "rf_tcn_seed_stability" / "results" / "seed2026" / "best_model.pt"))
WARMUP_UPDATES = 50
REQUESTED_UPDATES = 6119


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


def load_model(device: torch.device) -> ContextTCN:
    if not C1_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Final RF-TCN checkpoint not found: {C1_CHECKPOINT}. "
            "Run 06_sci_evaluation/rf_tcn_seed_stability/scripts/run_rf_tcn_seed_stability.py "
            "or set RF_TCN_CHECKPOINT to a local checkpoint path."
        )
    model = ContextTCN().to(device)
    model.load_state_dict(torch.load(C1_CHECKPOINT, map_location=device))
    model.eval()
    return model


def summarize(values: np.ndarray) -> dict[str, float]:
    return {
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "max_ms": float(np.max(values)),
    }


def build_scaler_source() -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    bundle = build_bundle(
        100,
        feature_set="causal_phase_only",
        split_manifest_path=ROOT / "results_train_only_alignment" / "splits" / "split_manifest.csv",
        pipeline="online",
    )
    return (
        bundle.signal_mean.astype(np.float32),
        bundle.signal_std.astype(np.float32),
        {
            "feature_names": bundle.feature_names,
            "scaler_source": "training windows from finalized train-only split via build_bundle; not the benchmarked streaming feature path",
            "feature_count": int(len(bundle.feature_names)),
        },
    )


def benchmark_device(
    device_name: str,
    raw: np.ndarray,
    channel_names: list[str],
    signal_mean: np.ndarray,
    signal_std: np.ndarray,
    max_updates: int = REQUESTED_UPDATES,
) -> tuple[pd.DataFrame, dict[str, object]]:
    device = torch.device(device_name)
    model = load_model(device)
    processor = StreamingOnlineFeatureProcessor(channel_names)
    window_samples = int(round(WINDOW_MS / 1000 * EMG_FS))
    stride_samples = int(round(STRIDE_MS / 1000 * EMG_FS))
    buffer: deque[np.ndarray] = deque(maxlen=window_samples)
    rows = []
    accumulated_update_ms = 0.0
    accumulated_new_samples = 0
    accumulated_video_frames = 0
    formal_update_idx = 0
    sample_count = raw.shape[1]

    try:
        from tqdm import tqdm

        progress = tqdm(total=max_updates, desc=f"RF-TCN final runtime {device_name}", unit="update")
    except Exception:
        progress = None

    with torch.no_grad():
        for sample_idx in range(sample_count):
            if sample_idx >= window_samples and sample_idx % stride_samples == 0 and len(buffer) == window_samples:
                t_window = time.perf_counter()
                window = np.stack(list(buffer), axis=1).astype(np.float32, copy=False)
                window_assembly_ms = (time.perf_counter() - t_window) * 1000.0

                t_prepare = time.perf_counter()
                x = ((window - signal_mean[:, None]) / signal_std[:, None]).astype(np.float32, copy=False)
                x_t = torch.from_numpy(x[None, :, :]).to(device)
                norm_tensor_ms = (time.perf_counter() - t_prepare) * 1000.0

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_model = time.perf_counter()
                model(x_t)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                model_ms = (time.perf_counter() - t_model) * 1000.0
                total_ms = accumulated_update_ms + window_assembly_ms + norm_tensor_ms + model_ms

                rows.append(
                    {
                        "device": device_name,
                        "formal_update_idx": formal_update_idx,
                        "anchor_sample": int(sample_idx),
                        "anchor_time_sec": sample_idx / EMG_FS,
                        "phase": "cold_start" if formal_update_idx == 0 else ("warmup" if formal_update_idx < WARMUP_UPDATES else "timed"),
                        "new_raw_samples_processed": int(accumulated_new_samples),
                        "new_video_frames_processed": int(accumulated_video_frames),
                        "stateful_feature_context_update_ms": accumulated_update_ms,
                        "window_assembly_ms": window_assembly_ms,
                        "normalization_tensor_transfer_ms": norm_tensor_ms,
                        "model_inference_ms": model_ms,
                        "complete_update_ms": total_ms,
                        "deadline_ms": STRIDE_MS,
                        "deadline_met": bool(total_ms < STRIDE_MS),
                    }
                )
                formal_update_idx += 1
                if progress is not None:
                    progress.update(1)
                accumulated_update_ms = 0.0
                accumulated_new_samples = 0
                accumulated_video_frames = 0
                if len(rows) >= max_updates:
                    break

            t_update = time.perf_counter()
            snapshot = processor.update(sample_idx, raw[:, sample_idx], feature_set="causal_phase_only")
            accumulated_update_ms += (time.perf_counter() - t_update) * 1000.0
            accumulated_new_samples += 1
            accumulated_video_frames += int(snapshot.new_video_frames_processed)
            buffer.append(snapshot.full_feature)

    if progress is not None:
        progress.close()
    log = pd.DataFrame(rows)
    if log.empty:
        raise RuntimeError(f"No runtime updates recorded for {device_name}.")
    cold = log.iloc[0]
    steady = log[log["phase"].eq("timed")].copy()
    if steady.empty:
        raise RuntimeError(f"No steady-state timed updates recorded for {device_name}.")
    miss_count = int((~steady["deadline_met"]).sum())

    component_rows = {}
    for col in [
        "stateful_feature_context_update_ms",
        "window_assembly_ms",
        "normalization_tensor_transfer_ms",
        "model_inference_ms",
        "complete_update_ms",
    ]:
        component_rows[col] = summarize(steady[col].to_numpy(float))
    summary = {
        "device": device_name,
        "benchmark_label": "online streaming computational benchmark",
        "checkpoint": str(C1_CHECKPOINT),
        "parameters": count_parameters(model),
        "cold_start_complete_update_ms": float(cold["complete_update_ms"]),
        "warmup_updates": WARMUP_UPDATES,
        "timed_updates": int(len(steady)),
        "deadline_ms": STRIDE_MS,
        "deadline_miss_count": miss_count,
        "deadline_miss_percent": float(100.0 * miss_count / len(steady)),
        "components": component_rows,
    }
    return log, summary


def summary_rows(summaries: list[dict[str, object]]) -> pd.DataFrame:
    rows = []
    for summary in summaries:
        for component, stats in summary["components"].items():
            rows.append(
                {
                    "device": summary["device"],
                    "component": component,
                    "median_ms": stats["median_ms"],
                    "p95_ms": stats["p95_ms"],
                    "p99_ms": stats["p99_ms"],
                    "max_ms": stats["max_ms"],
                    "deadline_miss_count": summary["deadline_miss_count"] if component == "complete_update_ms" else "",
                    "deadline_miss_percent": summary["deadline_miss_percent"] if component == "complete_update_ms" else "",
                    "timed_updates": summary["timed_updates"],
                    "cold_start_complete_update_ms": summary["cold_start_complete_update_ms"] if component == "complete_update_ms" else "",
                }
            )
    return pd.DataFrame(rows)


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


def write_report(summary_df: pd.DataFrame, summaries: list[dict[str, object]], scaler_meta: dict[str, object], raw_meta: dict[str, object]) -> None:
    cpu = next(s for s in summaries if s["device"] == "cpu")
    gpu = next((s for s in summaries if s["device"] == "cuda"), None)
    lines = [
        "# Final RF-TCN Runtime Benchmark",
        "",
        "This is an online streaming computational benchmark, not hard real-time certification and not sensor-to-actuator latency.",
        "",
        "## Benchmarked Path",
        "raw/stateful online context update -> causal contact/phase feature update -> 6-channel causal_phase_only feature vector/window -> training-scaler normalization -> tensor transfer -> RF-TCN inference.",
        "",
        "The benchmarked feature path is generated by `StreamingOnlineFeatureProcessor.update(..., feature_set=\"causal_phase_only\")` from raw PCM samples and the unfilled marker trajectory. Precomputed cached `bundle.features` are not used as the timed feature source.",
        "",
        "## Protocol",
        "- Model: final RF-TCN seed-2026 checkpoint",
        "- Horizon: 100 ms",
        "- Update stride/deadline: 50 ms",
        f"- Requested chronological updates: {REQUESTED_UPDATES}",
        f"- Warm-up updates before steady-state timing: {WARMUP_UPDATES}",
        "- Devices: CPU and CUDA when available",
        "",
        "## Steady-State Component Timing",
        md_table(summary_df),
        "",
        "## Cold Start",
        f"- CPU cold-start complete update: {cpu['cold_start_complete_update_ms']:.6f} ms",
    ]
    if gpu is not None:
        lines.append(f"- CUDA cold-start complete update: {gpu['cold_start_complete_update_ms']:.6f} ms")
    lines += [
        "",
        "## Source Notes",
        f"- Raw EMG source: {raw_meta.get('raw_pcm_dir')}",
        f"- Raw sample count: {raw_meta.get('sample_count')}",
        f"- Scaler source: {scaler_meta.get('scaler_source')}",
        f"- Git commit at runtime: {git_commit_hash()}",
    ]
    (OUT_ROOT / "FINAL_RF_TCN_RUNTIME_FINAL.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    signal_mean, signal_std, scaler_meta = build_scaler_source()
    raw, channel_names, raw_meta = load_raw_pcm_channels()
    logs = []
    summaries = []
    for device_name in ["cpu", "cuda"]:
        if device_name == "cuda" and not torch.cuda.is_available():
            continue
        log, summary = benchmark_device(device_name, raw, channel_names, signal_mean, signal_std)
        logs.append(log)
        summaries.append(summary)
    runtime_updates = pd.concat(logs, ignore_index=True)
    runtime_updates.to_csv(OUT_ROOT / "runtime_updates.csv", index=False, encoding="utf-8-sig")
    summary_df = summary_rows(summaries)
    summary_df.to_csv(OUT_ROOT / "runtime_summary.csv", index=False, encoding="utf-8-sig")
    metadata = {
        "benchmark_label": "online streaming computational benchmark",
        "not_hard_real_time_certification": True,
        "not_sensor_to_actuator_latency": True,
        "checkpoint": str(C1_CHECKPOINT),
        "horizon_ms": 100,
        "window_ms": WINDOW_MS,
        "stride_ms": STRIDE_MS,
        "requested_updates": REQUESTED_UPDATES,
        "warmup_updates": WARMUP_UPDATES,
        "devices": [s["device"] for s in summaries],
        "scaler_meta": scaler_meta,
        "raw_meta": raw_meta,
        "hardware": {
            "cpu_model": platform.processor(),
            "runtime": runtime_info(),
        },
        "summaries": summaries,
        "git_commit": git_commit_hash(),
    }
    write_json(OUT_ROOT / "runtime_metadata.json", metadata)
    write_report(summary_df, summaries, scaler_meta, raw_meta)

    cpu = next(s for s in summaries if s["device"] == "cpu")
    gpu = next((s for s in summaries if s["device"] == "cuda"), None)
    cpu_complete = cpu["components"]["complete_update_ms"]
    if gpu is None:
        gpu_complete = {"p95_ms": float("nan"), "p99_ms": float("nan")}
        gpu_miss = float("nan")
        gpu_cold = float("nan")
        timed = cpu["timed_updates"]
    else:
        gpu_complete = gpu["components"]["complete_update_ms"]
        gpu_miss = gpu["deadline_miss_percent"]
        gpu_cold = gpu["cold_start_complete_update_ms"]
        timed = gpu["timed_updates"]
    print(f"CPU_COMPLETE_P95_MS = {cpu_complete['p95_ms']:.6f}")
    print(f"CPU_COMPLETE_P99_MS = {cpu_complete['p99_ms']:.6f}")
    print(f"CPU_DEADLINE_MISS_PERCENT = {cpu['deadline_miss_percent']:.6f}")
    print(f"GPU_COMPLETE_P95_MS = {gpu_complete['p95_ms']:.6f}")
    print(f"GPU_COMPLETE_P99_MS = {gpu_complete['p99_ms']:.6f}")
    print(f"GPU_DEADLINE_MISS_PERCENT = {gpu_miss:.6f}")
    print(f"GPU_COLD_START_MS = {gpu_cold:.6f}")
    print(f"TIMED_UPDATES = {timed}")
    print("NEW_TRAINING_RUNS = 0")
    print(f"RUNTIME_CODE_COMMIT = {git_commit_hash()}")


if __name__ == "__main__":
    main()
