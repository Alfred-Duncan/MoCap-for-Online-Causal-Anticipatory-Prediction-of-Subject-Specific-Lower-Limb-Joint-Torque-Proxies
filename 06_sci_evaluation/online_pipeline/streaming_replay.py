from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from sci_common import EMG_FS, STRIDE_MS, WINDOW_MS, load_segments
from online_pipeline.online_emg import load_raw_pcm_channels
from online_pipeline.streaming_features import StreamingOnlineFeatureProcessor


@dataclass(frozen=True)
class StreamingReplayResult:
    emg_clean: np.ndarray
    engineered_emg: np.ndarray
    phase_conditions: np.ndarray
    features: np.ndarray
    feature_names: list[str]
    model_inputs: np.ndarray
    anchor_samples: np.ndarray


def replay_online_stream(
    sample_count: int | None = None,
    window_ms: int = WINDOW_MS,
    stride_ms: int = STRIDE_MS,
    feature_set: str = "emg_causal_phase",
) -> StreamingReplayResult:
    raw, names, _ = load_raw_pcm_channels()
    segments = load_segments()
    if sample_count is None:
        sample_count = min(raw.shape[1], int(segments["end_sample"].max()) + 1)
    raw = raw[:, :sample_count]

    processor = StreamingOnlineFeatureProcessor(names)
    feature_names = processor.feature_names(feature_set)
    window_samples = int(round(window_ms / 1000 * EMG_FS))
    stride_samples = int(round(stride_ms / 1000 * EMG_FS))
    buffer: deque[np.ndarray] = deque(maxlen=window_samples)

    clean_rows: list[np.ndarray] = []
    engineered_rows: list[np.ndarray] = []
    phase_rows: list[np.ndarray] = []
    feature_rows: list[np.ndarray] = []
    model_inputs = []
    anchors = []
    for sample_idx in range(sample_count):
        if sample_idx >= window_samples and sample_idx % stride_samples == 0:
            model_inputs.append(np.stack(list(buffer), axis=1).astype(np.float32))
            anchors.append(sample_idx)
        snapshot = processor.update(sample_idx, raw[:, sample_idx], feature_set=feature_set)
        buffer.append(snapshot.full_feature)
        clean_rows.append(snapshot.cleaned_emg)
        engineered_rows.append(snapshot.engineered_emg)
        phase_rows.append(snapshot.phase_condition)
        feature_rows.append(snapshot.full_feature)

    return StreamingReplayResult(
        emg_clean=np.stack(clean_rows, axis=1).astype(np.float32),
        engineered_emg=np.stack(engineered_rows, axis=1).astype(np.float32),
        phase_conditions=np.stack(phase_rows, axis=0).astype(np.float32),
        features=np.stack(feature_rows, axis=1).astype(np.float32),
        feature_names=feature_names,
        model_inputs=np.asarray(model_inputs, dtype=np.float32),
        anchor_samples=np.asarray(anchors, dtype=np.int64),
    )

