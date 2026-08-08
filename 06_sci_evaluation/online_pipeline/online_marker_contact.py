from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sci_common import (
    CAUSAL_CONTACT_COLS,
    CONTACT_DEBOUNCE_OFF_FRAMES,
    CONTACT_DEBOUNCE_ON_FRAMES,
    CONTACT_FORE_Z_M,
    CONTACT_REAR_Z_M,
    DEFAULT_UNFILLED_KINEMATICS_CSV,
    OVERLAP_SAMPLES,
    causal_zero_order_hold,
)


@dataclass(frozen=True)
class OnlineMarkerConfig:
    marker_hold_max_frames: int = 30
    rear_threshold_m: float = CONTACT_REAR_Z_M
    fore_threshold_m: float = CONTACT_FORE_Z_M
    debounce_on_frames: int = CONTACT_DEBOUNCE_ON_FRAMES
    debounce_off_frames: int = CONTACT_DEBOUNCE_OFF_FRAMES


class StreamingDebouncedContact:
    def __init__(self, on_frames: int, off_frames: int) -> None:
        self.on_frames = on_frames
        self.off_frames = off_frames
        self.state = False
        self.on_count = 0
        self.off_count = 0

    def update(self, raw_contact: bool, valid: bool = True) -> bool:
        if not valid:
            return self.state
        if raw_contact:
            self.on_count += 1
            self.off_count = 0
        else:
            self.off_count += 1
            self.on_count = 0
        if not self.state and self.on_count >= self.on_frames:
            self.state = True
        elif self.state and self.off_count >= self.off_frames:
            self.state = False
        return self.state


class StreamingMarkerContactEstimator:
    def __init__(self, config: OnlineMarkerConfig | None = None) -> None:
        self.config = config or OnlineMarkerConfig()
        self.last_z_m = np.array([np.inf, np.inf], dtype=np.float32)
        self.marker_age = np.full(2, self.config.marker_hold_max_frames + 1, dtype=np.int32)
        self.rear_contact = StreamingDebouncedContact(self.config.debounce_on_frames, self.config.debounce_off_frames)
        self.fore_contact = StreamingDebouncedContact(self.config.debounce_on_frames, self.config.debounce_off_frames)

    def update_frame(self, c_z_mm: float, d_z_mm: float) -> tuple[np.ndarray, np.ndarray]:
        values_mm = np.array([c_z_mm, d_z_mm], dtype=np.float32)
        marker_valid = np.zeros(2, dtype=bool)
        held = np.empty(2, dtype=np.float32)
        for ch, value_mm in enumerate(values_mm):
            if np.isfinite(value_mm):
                self.last_z_m[ch] = value_mm / 1000.0
                self.marker_age[ch] = 0
            else:
                self.marker_age[ch] += 1
            marker_valid[ch] = self.marker_age[ch] <= self.config.marker_hold_max_frames
            held[ch] = self.last_z_m[ch]

        rear = self.rear_contact.update(bool(held[0] <= self.config.rear_threshold_m), valid=bool(marker_valid[0]))
        fore = self.fore_contact.update(bool(held[1] <= self.config.fore_threshold_m), valid=bool(marker_valid[1]))
        contact = np.array([rear or fore, rear, fore], dtype=np.float32)
        return contact, marker_valid


def causal_marker_hold(
    marker_csv: Path = DEFAULT_UNFILLED_KINEMATICS_CSV,
    n_frames: int | None = None,
    config: OnlineMarkerConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, object]]:
    cfg = config or OnlineMarkerConfig()
    df = pd.read_csv(marker_csv, encoding="utf-8-sig", usecols=["C_Z_mm", "D_Z_mm"])
    if n_frames is not None:
        df = df.iloc[:n_frames].copy()
    z = df[["C_Z_mm", "D_Z_mm"]].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32) / 1000.0
    held = np.empty_like(z, dtype=np.float32)
    valid = np.zeros_like(z, dtype=bool)
    last = np.array([np.inf, np.inf], dtype=np.float32)
    age = np.full(2, cfg.marker_hold_max_frames + 1, dtype=np.int32)
    for i in range(z.shape[0]):
        for ch in range(2):
            value = z[i, ch]
            if np.isfinite(value):
                last[ch] = value
                age[ch] = 0
            else:
                age[ch] += 1
            held[i, ch] = last[ch]
            valid[i, ch] = age[ch] <= cfg.marker_hold_max_frames
    meta = {
        "source_marker_csv": str(marker_csv),
        "source_marker_columns": ["C_Z_mm", "D_Z_mm"],
        "marker_missing_handling": "last valid observation hold",
        "marker_hold_max_frames": cfg.marker_hold_max_frames,
        "future_marker_used": False,
        "linear_interpolation_used": False,
        "backward_fill_used": False,
        "valid_frame_fraction": float(np.mean(valid)),
    }
    return held, valid, ["C_Z_m_hold", "D_Z_m_hold"], meta


def online_contact_frames(
    marker_csv: Path = DEFAULT_UNFILLED_KINEMATICS_CSV,
    n_frames: int | None = None,
    config: OnlineMarkerConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, object]]:
    cfg = config or OnlineMarkerConfig()
    df = pd.read_csv(marker_csv, encoding="utf-8-sig", usecols=["C_Z_mm", "D_Z_mm"])
    if n_frames is not None:
        df = df.iloc[:n_frames].copy()
    estimator = StreamingMarkerContactEstimator(cfg)
    contacts = []
    valid_rows = []
    for _, row in df.iterrows():
        contact, marker_valid = estimator.update_frame(
            pd.to_numeric(row["C_Z_mm"], errors="coerce"),
            pd.to_numeric(row["D_Z_mm"], errors="coerce"),
        )
        contacts.append(contact)
        valid_rows.append(marker_valid)
    contact = np.asarray(contacts, dtype=np.float32)
    marker_valid = np.asarray(valid_rows, dtype=bool)
    _, _, _, marker_meta = causal_marker_hold(marker_csv, n_frames=n_frames, config=cfg)
    meta = {
        **marker_meta,
        "contact_source": "unfilled marker trajectory with causal hold",
        "invalid_marker_contact_policy": "invalid marker holds previous confirmed contact state; invalid is not interpreted as no-contact",
        "rear_threshold_m": cfg.rear_threshold_m,
        "fore_threshold_m": cfg.fore_threshold_m,
        "debounce_on_frames": cfg.debounce_on_frames,
        "debounce_off_frames": cfg.debounce_off_frames,
        "contact_detection_delay_ms": 1000.0 * max(cfg.debounce_on_frames, cfg.debounce_off_frames) / 60.0,
        "future_contact_correction_used": False,
        "backward_time_shift_applied": False,
    }
    return contact, marker_valid, CAUSAL_CONTACT_COLS, meta


def load_online_contact_conditions(
    marker_csv: Path = DEFAULT_UNFILLED_KINEMATICS_CSV,
    sample_count: int = OVERLAP_SAMPLES,
    n_frames: int | None = None,
) -> tuple[np.ndarray, list[str], dict[str, object]]:
    frames, marker_valid, names, meta = online_contact_frames(marker_csv, n_frames=n_frames)
    cond = causal_zero_order_hold(frames, sample_count).astype(np.float32)
    valid_samples = causal_zero_order_hold(marker_valid.astype(np.float32), sample_count).astype(bool)
    meta = {
        **meta,
        "resampling_method": "previous-frame zero-order hold",
        "sample_count": int(sample_count),
        "sample_valid_fraction": float(np.mean(valid_samples)),
    }
    return cond, names, meta
