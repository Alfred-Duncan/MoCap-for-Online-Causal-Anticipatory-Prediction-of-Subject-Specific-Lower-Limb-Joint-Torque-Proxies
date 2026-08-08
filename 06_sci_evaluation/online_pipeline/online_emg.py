from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sci_common import DEFAULT_RAW_PCM_DIR, EMG_FS


@dataclass(frozen=True)
class OnlineEMGConfig:
    fs: int = EMG_FS
    baseline_window_ms: int = 1000
    near_zero_threshold: float = 1e-3
    spike_mad_threshold: float = 12.0
    max_short_gap_ms: int = 24
    min_mad: float = 1e-6

    @property
    def baseline_window_samples(self) -> int:
        return max(3, int(round(self.baseline_window_ms / 1000 * self.fs)))

    @property
    def max_short_gap_samples(self) -> int:
        return max(1, int(round(self.max_short_gap_ms / 1000 * self.fs)))


def detect_pcm_dtype(file_path: Path) -> np.dtype:
    size = file_path.stat().st_size
    if size % np.dtype(np.float64).itemsize == 0:
        probe = np.fromfile(file_path, dtype=np.float64, count=min(20_000, size // 8))
        finite = probe[np.isfinite(probe)]
        if finite.size and 0 < float(np.median(np.abs(finite))) < 1:
            return np.dtype(np.float64)
    if size % np.dtype(np.float32).itemsize == 0:
        return np.dtype(np.float32)
    if size % np.dtype(np.int16).itemsize == 0:
        return np.dtype(np.int16)
    raise ValueError(f"Cannot infer PCM dtype: {file_path}")


def load_raw_pcm_channels(raw_pcm_dir: Path = DEFAULT_RAW_PCM_DIR) -> tuple[np.ndarray, list[str], dict[str, object]]:
    files = sorted(path for path in raw_pcm_dir.glob("*.pcm") if path.is_file())
    if not files:
        raise FileNotFoundError(f"No raw .pcm files found in {raw_pcm_dir}")
    arrays = []
    dtypes = {}
    for path in files:
        dtype = detect_pcm_dtype(path)
        dtypes[path.name] = str(dtype)
        arrays.append(np.fromfile(path, dtype=dtype).astype(np.float32))
    n = min(arr.size for arr in arrays)
    meta = {
        "source": "original raw PCM files",
        "raw_pcm_dir": str(raw_pcm_dir),
        "files": [path.name for path in files],
        "dtypes": dtypes,
        "sample_count": int(n),
    }
    return np.stack([arr[:n] for arr in arrays], axis=0), [path.stem for path in files], meta


class StreamingEMGCleaner:
    def __init__(self, n_channels: int, config: OnlineEMGConfig | None = None) -> None:
        self.config = config or OnlineEMGConfig()
        self.history = [deque(maxlen=self.config.baseline_window_samples) for _ in range(n_channels)]
        self.last_valid = np.zeros(n_channels, dtype=np.float32)
        self.has_valid = np.zeros(n_channels, dtype=bool)
        self.dropout_duration = np.zeros(n_channels, dtype=np.int32)

    def update(self, sample: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sample = np.asarray(sample, dtype=np.float32)
        cleaned = np.empty_like(sample)
        valid_mask = np.ones(sample.shape[0], dtype=bool)
        for ch, value in enumerate(sample):
            hist = np.asarray(self.history[ch], dtype=np.float32)
            finite = hist[np.isfinite(hist)]
            if finite.size:
                median = float(np.median(finite))
                mad = float(np.median(np.abs(finite - median)))
                mad = max(mad, self.config.min_mad)
            else:
                median = float(value) if np.isfinite(value) else 0.0
                mad = max(abs(median), self.config.min_mad)

            near_zero = (not np.isfinite(value)) or abs(float(value)) <= self.config.near_zero_threshold
            spike = abs(float(value) - median) > self.config.spike_mad_threshold * mad
            is_valid = not (near_zero or spike)
            valid_mask[ch] = is_valid
            if is_valid:
                cleaned[ch] = value
                self.last_valid[ch] = value
                self.has_valid[ch] = True
                self.dropout_duration[ch] = 0
            else:
                cleaned[ch] = self.last_valid[ch] if self.has_valid[ch] else median
                self.dropout_duration[ch] += 1
            self.history[ch].append(float(cleaned[ch]))
        return cleaned, valid_mask, self.dropout_duration.copy()


def clean_emg_streaming(raw: np.ndarray, config: OnlineEMGConfig | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    raw = np.asarray(raw, dtype=np.float32)
    cleaner = StreamingEMGCleaner(raw.shape[0], config=config)
    cleaned = np.empty_like(raw, dtype=np.float32)
    validity = np.empty_like(raw, dtype=bool)
    dropout = np.empty_like(raw, dtype=np.int32)
    for i in range(raw.shape[1]):
        cleaned[:, i], validity[:, i], dropout[:, i] = cleaner.update(raw[:, i])
    cfg = cleaner.config
    meta = {
        "algorithm": "single-pass streaming causal EMG cleaner",
        "near_zero_threshold": cfg.near_zero_threshold,
        "causal_rolling_baseline": "median and MAD over trailing history only",
        "baseline_window_ms": cfg.baseline_window_ms,
        "baseline_window_samples": cfg.baseline_window_samples,
        "spike_mad_threshold": cfg.spike_mad_threshold,
        "bad_sample_replacement": "last observation carried forward",
        "max_short_gap_ms": cfg.max_short_gap_ms,
        "future_samples_used": False,
        "centered_filtering_used": False,
        "backward_fill_used": False,
        "valid_fraction": float(np.mean(validity)),
        "max_dropout_duration_samples": int(np.max(dropout)) if dropout.size else 0,
    }
    return cleaned, validity, dropout, meta


def load_online_cleaned_emg(sample_count: int | None = None, raw_pcm_dir: Path = DEFAULT_RAW_PCM_DIR) -> tuple[np.ndarray, list[str], dict[str, object]]:
    raw, names, raw_meta = load_raw_pcm_channels(raw_pcm_dir)
    if sample_count is not None:
        raw = raw[:, :sample_count]
    cleaned, validity, dropout, clean_meta = clean_emg_streaming(raw)
    meta = {
        **raw_meta,
        **clean_meta,
        "sample_count": int(cleaned.shape[1]),
        "validity_mask_shape": list(validity.shape),
        "dropout_duration_shape": list(dropout.shape),
    }
    return cleaned, names, meta

