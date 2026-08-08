from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from sci_common import (
    CausalWindow,
    COARSE_PHASES,
    DATASETS_DIR,
    EMG_FS,
    FEATURE_LOOKBACK_MS,
    JOINT_NAMES,
    SPLITS_DIR,
    STRIDE_MS,
    WINDOW_MS,
    build_sample_phase_labels,
    feature_set_arrays,
    load_pcm_channels,
    load_oracle_phase_conditions,
    load_phase_conditions,
    load_segments,
    load_torque_proxy,
)


class SciDatasetBundle:
    def __init__(
        self,
        features: np.ndarray,
        feature_names: list[str],
        torque: np.ndarray,
        coarse_labels: np.ndarray,
        fine_labels: np.ndarray,
        windows: list[CausalWindow],
        signal_mean: np.ndarray,
        signal_std: np.ndarray,
        torque_mean: np.ndarray,
        torque_std: np.ndarray,
        coarse_to_id: dict[str, int],
        pipeline: str = "offline_reference",
        preprocessing_meta: dict[str, object] | None = None,
    ) -> None:
        self.features = features
        self.feature_names = feature_names
        self.torque = torque
        self.coarse_labels = coarse_labels
        self.fine_labels = fine_labels
        self.windows = windows
        self.signal_mean = signal_mean.astype(np.float32)
        self.signal_std = signal_std.astype(np.float32)
        self.torque_mean = torque_mean.astype(np.float32)
        self.torque_std = torque_std.astype(np.float32)
        self.coarse_to_id = coarse_to_id
        self.pipeline = pipeline
        self.preprocessing_meta = preprocessing_meta or {}

    def split_windows(self, split: str) -> list[CausalWindow]:
        return [w for w in self.windows if w.split == split]


def make_causal_windows(
    split_manifest: pd.DataFrame,
    horizon_ms: int,
    sample_count: int,
    window_ms: int = WINDOW_MS,
    stride_ms: int = STRIDE_MS,
    feature_lookback_ms: int = FEATURE_LOOKBACK_MS,
) -> list[CausalWindow]:
    window_samples = int(round(window_ms / 1000 * EMG_FS))
    stride_samples = int(round(stride_ms / 1000 * EMG_FS))
    horizon_samples = int(round(horizon_ms / 1000 * EMG_FS))
    lookback_samples = int(round(feature_lookback_ms / 1000 * EMG_FS))
    windows: list[CausalWindow] = []
    for _, row in split_manifest.iterrows():
        block_start = int(row["start_sample"])
        block_end = min(sample_count - 1, int(row["end_sample"]))
        min_anchor = block_start + window_samples + max(0, lookback_samples - 1)
        max_anchor = block_end - horizon_samples
        if max_anchor < min_anchor:
            continue
        anchor = min_anchor
        while anchor <= max_anchor:
            input_start = anchor - window_samples
            input_end = anchor
            target = anchor + horizon_samples
            if input_start >= block_start and input_end <= block_end + 1 and target <= block_end:
                windows.append(
                    CausalWindow(
                        input_start_sample=int(input_start),
                        input_end_sample=int(input_end),
                        anchor_sample=int(anchor),
                        target_sample=int(target),
                        prediction_horizon_ms=int(horizon_ms),
                        split=str(row["split"]),
                        episode_id=int(row["episode_id"]),
                        coarse_phase=str(row["coarse_phase"]),
                        fine_phase=str(row["fine_phase"]),
                    )
                )
            anchor += stride_samples
    return windows


def _fit_scalers(features: np.ndarray, torque: np.ndarray, windows: list[CausalWindow]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_windows = [w for w in windows if w.split == "train"]
    if not train_windows:
        raise RuntimeError("No train windows available for scaler fitting.")
    train_mask = np.zeros(features.shape[1], dtype=bool)
    target_idx = []
    for w in train_windows:
        train_mask[w.input_start_sample : w.input_end_sample] = True
        target_idx.append(w.target_sample)
    train_features = features[:, train_mask]
    signal_mean = train_features.mean(axis=1)
    signal_std = train_features.std(axis=1)
    signal_std[signal_std < 1e-6] = 1.0
    train_torque = torque[np.asarray(target_idx, dtype=int)]
    torque_mean = train_torque.mean(axis=0)
    torque_std = train_torque.std(axis=0)
    torque_std[torque_std < 1e-6] = 1.0
    return signal_mean.astype(np.float32), signal_std.astype(np.float32), torque_mean.astype(np.float32), torque_std.astype(np.float32)


def build_bundle(
    horizon_ms: int,
    feature_set: str = "emg_causal_phase",
    split_manifest_path: Path = SPLITS_DIR / "split_manifest.csv",
    window_ms: int = WINDOW_MS,
    stride_ms: int = STRIDE_MS,
    pipeline: str = "offline_reference",
) -> SciDatasetBundle:
    segments = load_segments()
    if pipeline in {"offline", "offline_reference"}:
        pipeline_name = "offline_reference"
        raw, names = load_pcm_channels()
        sample_count = min(raw.shape[1], int(segments["end_sample"].max()) + 1)
        raw = raw[:, :sample_count]
        phase_cond, phase_names = load_phase_conditions(sample_count=sample_count)
        preprocessing_meta: dict[str, object] = {
            "pipeline": "Offline-Reference",
            "emg_source": "cleaned_pcm_export",
            "marker_source": "approx_3d_right_leg_filled.csv",
        }
    elif pipeline in {"online", "online_causal"}:
        from online_pipeline.online_emg import load_online_cleaned_emg
        from online_pipeline.online_marker_contact import load_online_contact_conditions
        from online_pipeline.online_phase import online_phase_conditions

        pipeline_name = "online_causal"
        raw0, _ = load_pcm_channels()
        sample_count = min(raw0.shape[1], int(segments["end_sample"].max()) + 1)
        cache_path = DATASETS_DIR / f"online_causal_inputs_v2_n{sample_count}.npz"
        if cache_path.exists():
            cached = np.load(cache_path, allow_pickle=True)
            raw = cached["raw"].astype(np.float32)
            names = [str(x) for x in cached["names"].tolist()]
            phase_cond = cached["phase_cond"].astype(np.float32)
            phase_names = [str(x) for x in cached["phase_names"].tolist()]
            emg_meta = {"loaded_from_cache": str(cache_path)}
            contact_meta = {"loaded_from_cache": str(cache_path)}
            phase_meta = {"loaded_from_cache": str(cache_path)}
        else:
            raw, names, emg_meta = load_online_cleaned_emg(sample_count=sample_count)
            contact, _, contact_meta = load_online_contact_conditions(sample_count=sample_count)
            phase_cond, phase_names, phase_meta = online_phase_conditions(contact)
            DATASETS_DIR.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cache_path,
                raw=raw,
                names=np.asarray(names, dtype=object),
                phase_cond=phase_cond,
                phase_names=np.asarray(phase_names, dtype=object),
            )
        preprocessing_meta = {
            "pipeline": "Online-Causal",
            "emg": emg_meta,
            "contact": contact_meta,
            "phase": phase_meta,
            "torque_proxy_label_policy": "physics-derived torque proxy remains offline reference target, never model input",
        }
    else:
        raise ValueError(f"Unknown pipeline: {pipeline}")
    torque = load_torque_proxy(sample_count=sample_count)
    oracle_phase_cond, oracle_phase_names = load_oracle_phase_conditions(sample_count=sample_count)
    coarse_labels, fine_labels = build_sample_phase_labels(segments, sample_count)
    features, feature_names = feature_set_arrays(
        raw,
        names,
        phase_cond,
        phase_names,
        feature_set,
        oracle_phase_cond=oracle_phase_cond,
        oracle_phase_names=oracle_phase_names,
    )
    split_manifest = pd.read_csv(split_manifest_path, encoding="utf-8-sig")
    windows = make_causal_windows(split_manifest, horizon_ms, sample_count, window_ms=window_ms, stride_ms=stride_ms)
    if not windows:
        raise RuntimeError("No causal windows generated.")
    signal_mean, signal_std, torque_mean, torque_std = _fit_scalers(features, torque, windows)
    coarse_to_id = {name: i for i, name in enumerate(COARSE_PHASES)}
    for value in sorted(set(coarse_labels)):
        if value not in coarse_to_id:
            coarse_to_id[str(value)] = len(coarse_to_id)
    return SciDatasetBundle(
        features,
        feature_names,
        torque,
        coarse_labels,
        fine_labels,
        windows,
        signal_mean,
        signal_std,
        torque_mean,
        torque_std,
        coarse_to_id,
        pipeline=pipeline_name,
        preprocessing_meta=preprocessing_meta,
    )


def windows_to_frame(windows: list[CausalWindow]) -> pd.DataFrame:
    return pd.DataFrame([asdict(w) for w in windows])


class TorchWindowDataset:
    def __init__(self, bundle: SciDatasetBundle, split: str, augment: bool = False, noise_std: float = 0.01) -> None:
        self.bundle = bundle
        self.windows = bundle.split_windows(split)
        self.augment = augment
        self.noise_std = noise_std

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int):
        import torch

        w = self.windows[idx]
        x = self.bundle.features[:, w.input_start_sample : w.input_end_sample].astype(np.float32)
        x = (x - self.bundle.signal_mean[:, None]) / self.bundle.signal_std[:, None]
        if self.augment:
            scale = np.random.uniform(0.95, 1.05, size=(x.shape[0], 1)).astype(np.float32)
            x = x * scale + np.random.normal(0.0, self.noise_std, size=x.shape).astype(np.float32)
        y = self.bundle.torque[w.target_sample].astype(np.float32)
        y_norm = (y - self.bundle.torque_mean) / self.bundle.torque_std
        phase = self.bundle.coarse_to_id.get(w.coarse_phase, self.bundle.coarse_to_id.get("unknown", 0))
        return {
            "x": torch.from_numpy(x),
            "torque": torch.from_numpy(y_norm.astype(np.float32)),
            "torque_raw": torch.from_numpy(y.astype(np.float32)),
            "phase": torch.tensor(phase, dtype=torch.long),
            "input_start_sample": torch.tensor(w.input_start_sample, dtype=torch.long),
            "input_end_sample": torch.tensor(w.input_end_sample, dtype=torch.long),
            "anchor_sample": torch.tensor(w.anchor_sample, dtype=torch.long),
            "target_sample": torch.tensor(w.target_sample, dtype=torch.long),
            "episode_id": torch.tensor(w.episode_id, dtype=torch.long),
        }


def prediction_rows(bundle: SciDatasetBundle, windows: list[CausalWindow], pred: np.ndarray, oracle_pred: np.ndarray | None = None) -> pd.DataFrame:
    rows = []
    for w, p, op in zip(windows, pred, oracle_pred if oracle_pred is not None else [None] * len(windows)):
        true = bundle.torque[w.target_sample]
        row: dict[str, object] = {
            "input_start_sample": w.input_start_sample,
            "input_end_sample": w.input_end_sample,
            "anchor_sample": w.anchor_sample,
            "target_sample": w.target_sample,
            "time_sec": w.target_sample / EMG_FS,
            "horizon_ms": w.prediction_horizon_ms,
            "split": w.split,
            "episode_id": w.episode_id,
            "coarse_phase": w.coarse_phase,
            "fine_phase": w.fine_phase,
        }
        for j, name in enumerate(JOINT_NAMES):
            row[f"true_{name}"] = float(true[j])
            row[f"pred_{name}"] = float(p[j])
            if op is not None:
                row[f"oracle_pred_{name}"] = float(op[j])
        rows.append(row)
    return pd.DataFrame(rows)
