from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sci_common import (
    CAUSAL_PHASE_DEFAULT_DURATION_SEC,
    CAUSAL_PHASE_HISTORY_CYCLES,
    DEFAULT_UNFILLED_KINEMATICS_CSV,
    EMG_FS,
    FEATURE_LOOKBACK_MS,
    KIN_FPS,
    KIN_START_FRAME,
)
from online_pipeline.online_emg import OnlineEMGConfig, StreamingEMGCleaner
from online_pipeline.online_marker_contact import OnlineMarkerConfig, StreamingMarkerContactEstimator


@dataclass(frozen=True)
class StreamingFeatureSnapshot:
    cleaned_emg: np.ndarray
    engineered_emg: np.ndarray
    phase_condition: np.ndarray
    full_feature: np.ndarray
    new_video_frames_processed: int


class StreamingCausalEMGFeatureState:
    def __init__(self, channel_names: list[str], fs: int = EMG_FS, feature_window_ms: int = FEATURE_LOOKBACK_MS) -> None:
        self.channel_names = channel_names
        self.fs = fs
        self.window = max(1, int(round(feature_window_ms / 1000 * fs)))
        self.abs_windows = [deque(maxlen=self.window) for _ in channel_names]
        self.square_windows = [deque(maxlen=self.window) for _ in channel_names]
        self.prev_envelope = np.zeros(len(channel_names), dtype=np.float32)
        self.prev_rms = np.zeros(len(channel_names), dtype=np.float32)
        self.has_previous = False

    def update(self, cleaned: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cleaned = np.asarray(cleaned, dtype=np.float32)
        rectified = np.abs(cleaned).astype(np.float32)
        envelope = np.empty_like(cleaned, dtype=np.float32)
        rms = np.empty_like(cleaned, dtype=np.float32)
        for ch, value in enumerate(cleaned):
            self.abs_windows[ch].append(float(abs(value)))
            self.square_windows[ch].append(float(value * value))
            envelope[ch] = np.float32(np.mean(self.abs_windows[ch]))
            rms[ch] = np.float32(np.sqrt(np.mean(self.square_windows[ch]) + 1e-12))
        if self.has_previous:
            env_slope = (envelope - self.prev_envelope).astype(np.float32)
            rms_slope = (rms - self.prev_rms).astype(np.float32)
        else:
            env_slope = np.zeros_like(envelope, dtype=np.float32)
            rms_slope = np.zeros_like(rms, dtype=np.float32)
            self.has_previous = True
        self.prev_envelope = envelope.copy()
        self.prev_rms = rms.copy()
        return rectified, envelope, rms, env_slope, rms_slope

    def feature_names(self, include_raw: bool = True, include_engineered: bool = True) -> list[str]:
        names: list[str] = []
        if include_raw:
            names.extend([f"{name}__raw" for name in self.channel_names])
        if include_engineered:
            for prefix in ["rectified", "causal_envelope_50ms", "causal_rms_50ms", "causal_envelope_slope", "causal_rms_slope"]:
                names.extend([f"{name}__{prefix}" for name in self.channel_names])
            names.extend(
                [
                    "env_right_gastro_minus_left_gastro",
                    "env_right_peroneus_minus_left_peroneus",
                    "env_right_total_minus_left_total",
                    "env_right_left_ratio",
                    "rms_right_gastro_minus_left_gastro",
                    "rms_right_peroneus_minus_left_peroneus",
                    "rms_right_total_minus_left_total",
                    "rms_right_left_ratio",
                ]
            )
        return names

    def assemble_engineered(
        self,
        rectified: np.ndarray,
        envelope: np.ndarray,
        rms: np.ndarray,
        env_slope: np.ndarray,
        rms_slope: np.ndarray,
    ) -> np.ndarray:
        blocks: list[np.ndarray] = [rectified, envelope, rms, env_slope, rms_slope]
        if len(envelope) >= 4:
            eps = 1e-6
            right_env = envelope[0] + envelope[1]
            left_env = envelope[2] + envelope[3]
            right_rms = rms[0] + rms[1]
            left_rms = rms[2] + rms[3]
            bilateral = np.array(
                [
                    envelope[0] - envelope[2],
                    envelope[1] - envelope[3],
                    right_env - left_env,
                    (right_env - left_env) / (right_env + left_env + eps),
                    rms[0] - rms[2],
                    rms[1] - rms[3],
                    right_rms - left_rms,
                    (right_rms - left_rms) / (right_rms + left_rms + eps),
                ],
                dtype=np.float32,
            )
            blocks.append(bilateral)
        return np.concatenate(blocks).astype(np.float32)


class StreamingGaitPhaseEstimator:
    def __init__(
        self,
        fs: int = EMG_FS,
        history_cycles: int = CAUSAL_PHASE_HISTORY_CYCLES,
        default_duration_sec: float = CAUSAL_PHASE_DEFAULT_DURATION_SEC,
    ) -> None:
        self.fs = fs
        self.history_cycles = history_cycles
        self.default_duration_sec = default_duration_sec
        self.completed: list[float] = []
        self.current_start: int | None = None
        self.prev_stance = False
        self.fallback_samples = 0

    def update(self, sample_idx: int, stance: bool) -> float:
        if stance and not self.prev_stance:
            self.current_start = sample_idx
        if (not stance) and self.prev_stance and self.current_start is not None:
            self.completed.append((sample_idx - self.current_start) / float(self.fs))
            self.current_start = None
        phase = 0.0
        if stance and self.current_start is not None:
            history = self.completed[-self.history_cycles :]
            if history:
                expected = float(np.median(history))
            else:
                expected = float(self.default_duration_sec)
                self.fallback_samples += 1
            elapsed = (sample_idx - self.current_start) / float(self.fs)
            phase = float(np.clip(elapsed / max(expected, 1e-6), 0.0, 1.0))
        self.prev_stance = bool(stance)
        return phase


class StreamingOnlineFeatureProcessor:
    def __init__(
        self,
        channel_names: list[str],
        marker_csv: Path = DEFAULT_UNFILLED_KINEMATICS_CSV,
        emg_config: OnlineEMGConfig | None = None,
        marker_config: OnlineMarkerConfig | None = None,
    ) -> None:
        self.channel_names = channel_names
        self.cleaner = StreamingEMGCleaner(len(channel_names), emg_config or OnlineEMGConfig())
        self.emg_features = StreamingCausalEMGFeatureState(channel_names)
        self.marker_df = pd.read_csv(marker_csv, encoding="utf-8-sig", usecols=["C_Z_mm", "D_Z_mm"])
        self.marker = StreamingMarkerContactEstimator(marker_config or OnlineMarkerConfig())
        self.phase = StreamingGaitPhaseEstimator()
        self.last_processed_frame = -1
        self.current_contact = np.zeros(3, dtype=np.float32)
        self.current_marker_valid = np.zeros(2, dtype=bool)

    def feature_names(self, feature_set: str = "emg_causal_phase") -> list[str]:
        phase_names = self.phase_names()
        if feature_set == "engineered_emg":
            return self.emg_features.feature_names(include_raw=False, include_engineered=True)
        if feature_set == "contact_only":
            return phase_names[:3]
        if feature_set == "causal_phase_only":
            return phase_names
        if feature_set == "emg_contact":
            return self.emg_features.feature_names(include_raw=True, include_engineered=True) + phase_names[:3]
        if feature_set == "emg_causal_phase":
            return self.emg_features.feature_names(include_raw=True, include_engineered=True) + phase_names
        if feature_set == "raw_emg":
            return self.emg_features.feature_names(include_raw=True, include_engineered=False)
        raise ValueError(f"Unsupported online feature_set: {feature_set}")

    @staticmethod
    def phase_names() -> list[str]:
        return [
            "causal_stance_R",
            "causal_rear_contact_R",
            "causal_fore_contact_R",
            "causal_stance_phase",
            "causal_stance_phase_sin",
            "causal_stance_phase_cos",
        ]

    def _process_available_marker_frames(self, sample_idx: int) -> int:
        current_frame = int(np.floor(KIN_START_FRAME + sample_idx * KIN_FPS / EMG_FS))
        current_frame = min(current_frame, len(self.marker_df) - 1)
        processed = 0
        while self.last_processed_frame < current_frame:
            self.last_processed_frame += 1
            row = self.marker_df.iloc[self.last_processed_frame]
            self.current_contact, self.current_marker_valid = self.marker.update_frame(
                pd.to_numeric(row["C_Z_mm"], errors="coerce"),
                pd.to_numeric(row["D_Z_mm"], errors="coerce"),
            )
            processed += 1
        return processed

    def update(self, sample_idx: int, raw_emg_sample: np.ndarray, feature_set: str = "emg_causal_phase") -> StreamingFeatureSnapshot:
        cleaned, _, _ = self.cleaner.update(raw_emg_sample)
        rectified, envelope, rms, env_slope, rms_slope = self.emg_features.update(cleaned)
        engineered = self.emg_features.assemble_engineered(rectified, envelope, rms, env_slope, rms_slope)
        new_frames = self._process_available_marker_frames(sample_idx)
        phase = self.phase.update(sample_idx, bool(self.current_contact[0] > 0.5))
        phase_condition = np.concatenate(
            [
                self.current_contact.astype(np.float32),
                np.array([phase, np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)], dtype=np.float32),
            ]
        )
        emg_full = np.concatenate([cleaned.astype(np.float32), engineered], axis=0)
        if feature_set == "engineered_emg":
            full = engineered
        elif feature_set == "contact_only":
            full = phase_condition[:3]
        elif feature_set == "causal_phase_only":
            full = phase_condition
        elif feature_set == "emg_contact":
            full = np.concatenate([emg_full, phase_condition[:3]], axis=0)
        elif feature_set == "emg_causal_phase":
            full = np.concatenate([emg_full, phase_condition], axis=0)
        elif feature_set == "raw_emg":
            full = cleaned.astype(np.float32)
        else:
            raise ValueError(f"Unsupported online feature_set: {feature_set}")
        return StreamingFeatureSnapshot(
            cleaned_emg=cleaned.astype(np.float32),
            engineered_emg=engineered.astype(np.float32),
            phase_condition=phase_condition.astype(np.float32),
            full_feature=full.astype(np.float32),
            new_video_frames_processed=new_frames,
        )
