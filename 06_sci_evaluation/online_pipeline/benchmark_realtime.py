from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sci_common import EMG_FS, RESULTS_ONLINE_DIR, STRIDE_MS, WINDOW_MS, ensure_dirs, runtime_info, write_json
from sci_dataset import build_bundle
from train import build_torch_model
from online_pipeline.online_emg import load_raw_pcm_channels
from online_pipeline.streaming_features import StreamingOnlineFeatureProcessor


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {
        "mean_ms": float(np.mean(arr)),
        "median_ms": float(np.median(arr)),
        "std_ms": float(np.std(arr)),
        "p90_ms": float(np.percentile(arr, 90)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(np.max(arr)),
    }


def load_actual_model(run_dir: Path, bundle, device: torch.device) -> tuple[torch.nn.Module, dict[str, object]]:
    cfg_path = run_dir / "config.json"
    ckpt_path = run_dir / "best_model.pt"
    if not cfg_path.exists():
        raise FileNotFoundError(cfg_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    window_samples = int(round(WINDOW_MS / 1000 * EMG_FS))
    model = build_torch_model(
        str(config.get("model", "proposed_tcn")),
        bundle.features.shape[0],
        window_samples,
        len(bundle.coarse_to_id),
        int(config.get("hidden", 64)),
        float(config.get("dropout", 0.15)),
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    return model, {"config_path": str(cfg_path), "checkpoint_path": str(ckpt_path), **config}


def run_streaming_runtime(
    run_dir: Path,
    device_name: str,
    horizon_ms: int,
    max_updates: int | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    device = torch.device(device_name)
    bundle = build_bundle(horizon_ms, feature_set="emg_causal_phase", pipeline="online")
    model, model_meta = load_actual_model(run_dir, bundle, device)
    raw, names, _ = load_raw_pcm_channels()
    sample_count = min(raw.shape[1], bundle.features.shape[1])
    processor = StreamingOnlineFeatureProcessor(names)
    window_samples = int(round(WINDOW_MS / 1000 * EMG_FS))
    stride_samples = int(round(STRIDE_MS / 1000 * EMG_FS))
    buffer: deque[np.ndarray] = deque(maxlen=window_samples)
    phase_id = torch.zeros(1, dtype=torch.long, device=device)

    log_rows = []
    accumulated_processing_ms = 0.0
    accumulated_emg_ms = 0.0
    accumulated_marker_ms = 0.0
    accumulated_new_samples = 0
    accumulated_new_frames = 0
    with torch.no_grad():
        for sample_idx in range(sample_count):
            if sample_idx >= window_samples and sample_idx % stride_samples == 0 and len(buffer) == window_samples:
                t_buffer = time.perf_counter()
                window = np.stack(list(buffer), axis=1).astype(np.float32)
                feature_buffer_ms = (time.perf_counter() - t_buffer) * 1000.0

                t_norm = time.perf_counter()
                x = ((window - bundle.signal_mean[:, None]) / bundle.signal_std[:, None]).astype(np.float32)
                x_t = torch.from_numpy(x[None, :, :]).to(device)
                normalization_ms = (time.perf_counter() - t_norm) * 1000.0

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_model = time.perf_counter()
                model(x_t, oracle_phase=phase_id)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                model_ms = (time.perf_counter() - t_model) * 1000.0
                total_ms = accumulated_processing_ms + feature_buffer_ms + normalization_ms + model_ms
                log_rows.append(
                    {
                        "device": device.type,
                        "anchor_sample": sample_idx,
                        "anchor_time_sec": sample_idx / EMG_FS,
                        "horizon_ms": horizon_ms,
                        "new_emg_samples_processed": accumulated_new_samples,
                        "new_video_frames_processed": accumulated_new_frames,
                        "emg_processing_ms": accumulated_emg_ms,
                        "marker_contact_phase_ms": accumulated_marker_ms,
                        "feature_buffer_ms": feature_buffer_ms,
                        "normalization_ms": normalization_ms,
                        "model_inference_ms": model_ms,
                        "total_latency_ms": total_ms,
                        "deadline_ms": STRIDE_MS,
                        "deadline_met": bool(total_ms < STRIDE_MS),
                        "effective_anticipation_ms": horizon_ms - total_ms,
                    }
                )
                accumulated_processing_ms = 0.0
                accumulated_emg_ms = 0.0
                accumulated_marker_ms = 0.0
                accumulated_new_samples = 0
                accumulated_new_frames = 0
                if max_updates is not None and len(log_rows) >= max_updates:
                    break

            t_update = time.perf_counter()
            snapshot = processor.update(sample_idx, raw[:, sample_idx], feature_set="emg_causal_phase")
            update_ms = (time.perf_counter() - t_update) * 1000.0
            # The processor is stateful; timing is split into EMG-heavy sample update
            # and marker/phase work by whether a video frame arrived on this sample.
            if snapshot.new_video_frames_processed:
                accumulated_marker_ms += update_ms
            else:
                accumulated_emg_ms += update_ms
            accumulated_processing_ms += update_ms
            accumulated_new_samples += 1
            accumulated_new_frames += int(snapshot.new_video_frames_processed)
            buffer.append(snapshot.full_feature)

    log = pd.DataFrame(log_rows)
    miss_count = int((~log["deadline_met"]).sum()) if not log.empty else 0
    summary = {
        "device": device.type,
        "model": model_meta.get("model", "proposed_tcn"),
        "checkpoint_path": model_meta["checkpoint_path"],
        "config_path": model_meta["config_path"],
        "horizon_ms": horizon_ms,
        "n_updates": int(len(log)),
        "deadline_ms": STRIDE_MS,
        "deadline_miss_count": miss_count,
        "deadline_miss_rate": float(miss_count / len(log)) if len(log) else float("nan"),
        "model_inference": summarize(log["model_inference_ms"].tolist()) if not log.empty else {},
        "complete_end_to_end_update": summarize(log["total_latency_ms"].tolist()) if not log.empty else {},
    }
    return log, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark actual checkpoint with stateful Online-Causal replay.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--horizon-ms", type=int, default=100)
    parser.add_argument("--run-dir", type=Path, default=RESULTS_ONLINE_DIR / "proposed_tcn_h100_emg_causal_phase_seed2026")
    parser.add_argument("--quick-updates", type=int, default=0, help="Limit updates in quick mode; 0 means full logical replay.")
    args = parser.parse_args()

    ensure_dirs()
    max_updates = args.quick_updates if args.quick and args.quick_updates > 0 else None
    all_logs = []
    summaries = []
    cpu_log, cpu_summary = run_streaming_runtime(args.run_dir, "cpu", args.horizon_ms, max_updates=max_updates)
    all_logs.append(cpu_log)
    summaries.append(cpu_summary)
    if torch.cuda.is_available():
        gpu_log, gpu_summary = run_streaming_runtime(args.run_dir, "cuda", args.horizon_ms, max_updates=max_updates)
        all_logs.append(gpu_log)
        summaries.append(gpu_summary)

    runtime_log = pd.concat(all_logs, ignore_index=True)
    runtime_log.to_csv(RESULTS_ONLINE_DIR / "streaming_runtime_log.csv", index=False, encoding="utf-8-sig")
    latency_rows = []
    for summary in summaries:
        for component, key in [("model_inference", "model_inference"), ("complete_online_update", "complete_end_to_end_update")]:
            latency_rows.append({"component": component, "device": summary["device"], **summary[key]})
    pd.DataFrame(latency_rows).to_csv(RESULTS_ONLINE_DIR / "realtime_latency.csv", index=False, encoding="utf-8-sig")

    preferred = next((s for s in summaries if s["device"] == "cuda"), summaries[0])
    p95 = preferred["complete_end_to_end_update"]["p95_ms"]
    report = {
        "runtime": runtime_info(),
        "hardware": {
            "cpu_model": platform.processor(),
            "cpu_logical_cores": runtime_info().get("cpu_logical_cores"),
            "ram_gb": runtime_info().get("ram_gb"),
            "gpu": runtime_info().get("gpu_name"),
            "cuda_version": runtime_info().get("cuda_version"),
            "pytorch": runtime_info().get("torch"),
            "python": runtime_info().get("python"),
            "os": runtime_info().get("platform"),
        },
        "prediction_update_stride_ms": STRIDE_MS,
        "represented_signal_duration_sec": 306.45,
        "quick_max_updates": max_updates,
        "device_summaries": summaries,
        "primary_device": preferred["device"],
        "deadline_miss_count": preferred["deadline_miss_count"],
        "deadline_miss_rate": preferred["deadline_miss_rate"],
        "meets_20hz_update": bool(p95 < STRIDE_MS),
        "meets_20hz_update_rule": "PASS when p95 end-to-end computational latency is below the 50 ms update stride; deadline miss rate is reported separately from real per-update measurements.",
        "real_time_factor": float(preferred["complete_end_to_end_update"]["median_ms"] / STRIDE_MS),
        "latency_context": {
            "sensing_delay": "not measured; hardware synchronization unavailable",
            "contact_detection_delay_ms": 1000.0 * 2 / 60.0,
            "history_buffer_ms": WINDOW_MS,
            "history_buffer_is_computational_latency": False,
            "effective_anticipation_ms_at_100ms_p95_compute": 100.0 - p95,
            "effective_anticipation_note": "does not subtract sensor acquisition delay, hardware sync delay, or contact debounce decision delay",
        },
    }
    write_json(RESULTS_ONLINE_DIR / "streaming_runtime_summary.json", report)
    print(f"Saved realtime benchmark under: {RESULTS_ONLINE_DIR}")


if __name__ == "__main__":
    main()
