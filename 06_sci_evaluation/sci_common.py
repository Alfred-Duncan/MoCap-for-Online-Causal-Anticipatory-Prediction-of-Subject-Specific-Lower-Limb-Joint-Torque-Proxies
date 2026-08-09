from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
WORKED_FLOW = ROOT.parent
PROJECT_ROOT = WORKED_FLOW.parent

DEFAULT_RAW_PCM_DIR = PROJECT_ROOT / "电信号"
DEFAULT_PCM_DIR = DEFAULT_RAW_PCM_DIR / "cleaned_pcm_export"
DEFAULT_DATA_DIR = (
    PROJECT_ROOT
    / "sam2_workflow"
    / "tracking_results_sam2_markers_merged"
    / "paired_subset_20260504_135636"
    / "approx_3d_right_leg"
)
DEFAULT_UNFILLED_KINEMATICS_CSV = DEFAULT_DATA_DIR / "approx_3d_right_leg.csv"
DEFAULT_KINEMATICS_CSV = DEFAULT_DATA_DIR / "approx_3d_right_leg_filled.csv"
DEFAULT_TORQUE_CSV = DEFAULT_DATA_DIR / "approx_3d_right_leg_true3d_lagrange_jtf_torque.csv"
DEFAULT_SEGMENT_CSV = DEFAULT_DATA_DIR / "foot_activity_motion_segments_marked_kmh.csv"

RESULTS_DIR = Path(os.environ.get("SCI_RESULTS_DIR", ROOT / "results"))
RESULTS_ONLINE_DIR = Path(os.environ.get("SCI_RESULTS_ONLINE_DIR", ROOT / "results_online"))
FIGURES_DIR = Path(os.environ.get("SCI_FIGURES_DIR", ROOT / "figures"))
TABLES_DIR = Path(os.environ.get("SCI_TABLES_DIR", ROOT / "tables"))
SPLITS_DIR = Path(os.environ.get("SCI_SPLITS_DIR", ROOT / "splits"))
DATASETS_DIR = Path(os.environ.get("SCI_DATASETS_DIR", ROOT / "datasets"))
CONFIGS_DIR = Path(os.environ.get("SCI_CONFIGS_DIR", ROOT / "configs"))

EMG_FS = 1000
KIN_FPS = 60.0
KIN_START_FRAME = int(os.environ.get("SCI_KIN_START_FRAME", "493"))
OVERLAP_SAMPLES = 306450
WINDOW_MS = 500
STRIDE_MS = 50
FEATURE_LOOKBACK_MS = 50
PURGE_GAP_SEC = 2.0
SEED = 2026

TORQUE_COLS = [
    "tau_physio_hip_yaw_R_Nm_kg",
    "tau_physio_hip_pitch_R_Nm_kg",
    "tau_physio_knee_pitch_R_Nm_kg",
    "tau_physio_ankle_pitch_R_Nm_kg",
]
JOINT_NAMES = ["hip_yaw", "hip_pitch", "knee_pitch", "ankle_pitch"]
CONTACT_COLS = ["stance_R", "rear_contact_R", "fore_contact_R"]
CAUSAL_CONTACT_COLS = ["causal_stance_R", "causal_rear_contact_R", "causal_fore_contact_R"]
ORACLE_PHASE_COL = "stance_phase_R"
CONTACT_REAR_Z_M = 0.08
CONTACT_FORE_Z_M = 0.04
CONTACT_DEBOUNCE_ON_FRAMES = 2
CONTACT_DEBOUNCE_OFF_FRAMES = 2
CAUSAL_PHASE_HISTORY_CYCLES = 5
CAUSAL_PHASE_DEFAULT_DURATION_SEC = 0.70
COARSE_PHASES = [
    "stand",
    "speed_up_walk",
    "fast_jog",
    "slow_down_walk",
    "cross_step",
    "small_jump",
    "squat",
    "backward",
]


@dataclass(frozen=True)
class CausalWindow:
    input_start_sample: int
    input_end_sample: int
    anchor_sample: int
    target_sample: int
    prediction_horizon_ms: int
    split: str
    episode_id: int
    coarse_phase: str
    fine_phase: str


def ensure_dirs() -> None:
    for path in [RESULTS_DIR, RESULTS_ONLINE_DIR, FIGURES_DIR, TABLES_DIR, SPLITS_DIR, DATASETS_DIR, CONFIGS_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit_hash() -> str:
    try:
        out = subprocess.check_output(["git", "-C", str(WORKED_FLOW), "rev-parse", "HEAD"], text=True).strip()
        return out
    except Exception:
        return "unknown"


def runtime_info() -> dict[str, object]:
    info: dict[str, object] = {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "cpu_logical_cores": os.cpu_count(),
        "git_commit": git_commit_hash(),
    }
    try:
        import psutil

        info["ram_gb"] = round(psutil.virtual_memory().total / (1024**3), 2)
    except Exception:
        info["ram_gb"] = None
    try:
        import torch

        info.update(
            {
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cuda_version": torch.version.cuda,
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            }
        )
    except Exception as exc:
        info["torch_error"] = str(exc)
    return info


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def normalize_phase_name(phase: str) -> str:
    p = str(phase).strip().lower().replace("-", "_")
    if "squat" in p:
        return "squat"
    if "cross" in p:
        return "cross_step"
    if "small_jump" in p or p == "jump":
        return "small_jump"
    if "backward" in p or "back" in p:
        return "backward"
    if "fast_jog" in p or "jog" in p:
        return "fast_jog"
    if "speed_up" in p:
        return "speed_up_walk"
    if "slow_down" in p:
        return "slow_down_walk"
    if "initial_stand" in p or p == "stand":
        return "stand"
    return p.replace(" ", "_")


def legacy_normalize_phase_name(phase: str) -> str:
    p = str(phase).strip().lower().replace("-", "_")
    if "initial_stand" in p or p == "stand" or "stand" in p and "speed" not in p:
        return "stand"
    if "speed_up" in p:
        return "speed_up_walk"
    if "slow_down" in p:
        return "slow_down_walk"
    if "fast_jog" in p or "jog" in p:
        return "fast_jog"
    if "cross" in p:
        return "cross_step"
    if "jump" in p:
        return "small_jump"
    if "squat" in p:
        return "squat"
    if "backward" in p or "back" in p:
        return "backward"
    return p.replace(" ", "_")


def load_pcm_channels(pcm_dir: Path = DEFAULT_PCM_DIR) -> tuple[np.ndarray, list[str]]:
    files = sorted(p for p in pcm_dir.glob("*.pcm") if p.is_file())
    files = [p for p in files if p.suffix.lower() == ".pcm"]
    if not files:
        raise FileNotFoundError(f"No .pcm files found in {pcm_dir}")
    channels = [np.fromfile(path, dtype=np.float64).astype(np.float32) for path in files]
    names = [path.stem for path in files]
    n = min(ch.size for ch in channels)
    return np.stack([ch[:n] for ch in channels], axis=0), names


def sample_to_frame(samples: np.ndarray, kin_start_frame: int = KIN_START_FRAME, emg_fs: int = EMG_FS, kin_fps: float = KIN_FPS) -> np.ndarray:
    return kin_start_frame + samples.astype(np.float32) * (kin_fps / float(emg_fs))


def interpolate_frame_columns(df: pd.DataFrame, cols: list[str], sample_count: int) -> np.ndarray:
    frame_axis = np.arange(len(df), dtype=np.float32)
    sample_axis = sample_to_frame(np.arange(sample_count, dtype=np.float32))
    values = []
    for col in cols:
        series = pd.to_numeric(df[col], errors="coerce").interpolate(limit_direction="both").to_numpy(np.float32)
        values.append(np.interp(sample_axis, frame_axis, series).astype(np.float32))
    return np.stack(values, axis=1)


def causal_zero_order_hold(frame_values: np.ndarray, sample_count: int) -> np.ndarray:
    sample_frames = sample_to_frame(np.arange(sample_count, dtype=np.float32))
    frame_idx = np.floor(sample_frames).astype(int)
    frame_idx = np.clip(frame_idx, 0, len(frame_values) - 1)
    return frame_values[frame_idx]


def streaming_debounce(raw_contact: np.ndarray, on_frames: int, off_frames: int) -> np.ndarray:
    raw_bool = np.asarray(raw_contact).astype(bool)
    out = np.zeros(len(raw_bool), dtype=bool)
    state = False
    on_count = 0
    off_count = 0
    for i, value in enumerate(raw_bool):
        if value:
            on_count += 1
            off_count = 0
        else:
            off_count += 1
            on_count = 0
        if not state and on_count >= on_frames:
            state = True
        elif state and off_count >= off_frames:
            state = False
        out[i] = state
    return out


def load_causal_contact_frames(
    kinematics_csv: Path = DEFAULT_KINEMATICS_CSV,
    n_frames: int | None = None,
    rear_threshold_m: float = CONTACT_REAR_Z_M,
    fore_threshold_m: float = CONTACT_FORE_Z_M,
    rear_on_frames: int = CONTACT_DEBOUNCE_ON_FRAMES,
    rear_off_frames: int = CONTACT_DEBOUNCE_OFF_FRAMES,
    fore_on_frames: int = CONTACT_DEBOUNCE_ON_FRAMES,
    fore_off_frames: int = CONTACT_DEBOUNCE_OFF_FRAMES,
) -> tuple[np.ndarray, list[str], dict[str, object]]:
    df = pd.read_csv(kinematics_csv, encoding="utf-8-sig")
    if n_frames is not None:
        df = df.iloc[:n_frames].copy()
    if df.empty:
        raise RuntimeError("No kinematics frames available for causal contact.")
    hind_z = pd.to_numeric(df["C_Z_mm"], errors="coerce").ffill().fillna(np.inf).to_numpy(float) / 1000.0
    fore_z = pd.to_numeric(df["D_Z_mm"], errors="coerce").ffill().fillna(np.inf).to_numpy(float) / 1000.0
    rear_raw = hind_z <= rear_threshold_m
    fore_raw = fore_z <= fore_threshold_m
    rear = streaming_debounce(rear_raw, rear_on_frames, rear_off_frames)
    fore = streaming_debounce(fore_raw, fore_on_frames, fore_off_frames)
    stance = rear | fore
    contact = np.stack([stance, rear, fore], axis=1).astype(np.float32)
    meta = {
        "uses_future_frames": False,
        "source_kinematics_csv": str(kinematics_csv),
        "source_marker_columns": {"rear": "C_Z_mm", "fore": "D_Z_mm"},
        "rear_threshold_m": float(rear_threshold_m),
        "fore_threshold_m": float(fore_threshold_m),
        "rear_on_frames": int(rear_on_frames),
        "rear_off_frames": int(rear_off_frames),
        "fore_on_frames": int(fore_on_frames),
        "fore_off_frames": int(fore_off_frames),
        "debounce_method": "streaming causal state machine",
        "backward_time_shift_applied": False,
    }
    return contact, CAUSAL_CONTACT_COLS, meta


def load_torque_proxy(torque_csv: Path = DEFAULT_TORQUE_CSV, sample_count: int = OVERLAP_SAMPLES) -> np.ndarray:
    df = pd.read_csv(torque_csv, encoding="utf-8-sig")
    return interpolate_frame_columns(df, TORQUE_COLS, sample_count)


def causal_stance_phase_from_contacts(
    stance: np.ndarray,
    fs: int = EMG_FS,
    history_cycles: int = CAUSAL_PHASE_HISTORY_CYCLES,
    default_duration_sec: float = CAUSAL_PHASE_DEFAULT_DURATION_SEC,
) -> tuple[np.ndarray, dict[str, object]]:
    stance_bool = np.asarray(stance) > 0.5
    phase = np.zeros(len(stance_bool), dtype=np.float32)
    completed: list[float] = []
    current_start: int | None = None
    fallback_samples = 0
    for i, is_stance in enumerate(stance_bool):
        prev_stance = bool(stance_bool[i - 1]) if i > 0 else False
        if is_stance and not prev_stance:
            current_start = i
        if (not is_stance) and prev_stance and current_start is not None:
            completed.append((i - current_start) / float(fs))
            current_start = None
        if is_stance and current_start is not None:
            history = completed[-history_cycles:]
            if history:
                expected = float(np.median(history))
            else:
                expected = float(default_duration_sec)
                fallback_samples += 1
            elapsed = (i - current_start) / float(fs)
            phase[i] = np.float32(np.clip(elapsed / max(expected, 1e-6), 0.0, 1.0))
    meta = {
        "uses_future_samples": False,
        "algorithm": "single-pass streaming stance onset estimator",
        "completed_cycles_used": int(min(history_cycles, len(completed))),
        "total_completed_cycles_seen": int(len(completed)),
        "history_cycles": int(history_cycles),
        "fallback_policy": f"fixed default duration {default_duration_sec:.3f} s until completed stance cycles exist",
        "fallback_samples": int(fallback_samples),
    }
    return phase, meta


def load_contact_conditions(kinematics_csv: Path = DEFAULT_KINEMATICS_CSV, sample_count: int = OVERLAP_SAMPLES) -> tuple[np.ndarray, list[str]]:
    frame_contact, names, _ = load_causal_contact_frames(kinematics_csv)
    cond = causal_zero_order_hold(frame_contact, sample_count)
    return cond.astype(np.float32), names


def load_oracle_contact_conditions(torque_csv: Path = DEFAULT_TORQUE_CSV, sample_count: int = OVERLAP_SAMPLES) -> tuple[np.ndarray, list[str]]:
    df = pd.read_csv(torque_csv, encoding="utf-8-sig")
    cond = interpolate_frame_columns(df, CONTACT_COLS, sample_count)
    return cond.astype(np.float32), ["oracle_stance_R", "oracle_rear_contact_R", "oracle_fore_contact_R"]


def load_phase_conditions(kinematics_csv: Path = DEFAULT_KINEMATICS_CSV, sample_count: int = OVERLAP_SAMPLES) -> tuple[np.ndarray, list[str]]:
    contact, contact_names = load_contact_conditions(kinematics_csv, sample_count)
    phase, _ = causal_stance_phase_from_contacts(contact[:, 0])
    extra = np.stack([np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)], axis=1).astype(np.float32)
    cond = np.concatenate([contact, phase[:, None], extra], axis=1)
    return cond.astype(np.float32), contact_names + ["causal_stance_phase", "causal_stance_phase_sin", "causal_stance_phase_cos"]


def load_oracle_phase_conditions(torque_csv: Path = DEFAULT_TORQUE_CSV, sample_count: int = OVERLAP_SAMPLES) -> tuple[np.ndarray, list[str]]:
    df = pd.read_csv(torque_csv, encoding="utf-8-sig")
    oracle = interpolate_frame_columns(df, [ORACLE_PHASE_COL], sample_count)
    phase = np.clip(oracle[:, 0], 0.0, 1.0)
    extra = np.stack([np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)], axis=1).astype(np.float32)
    return np.concatenate([phase[:, None].astype(np.float32), extra], axis=1), [
        "oracle_stance_phase_R",
        "oracle_stance_phase_sin",
        "oracle_stance_phase_cos",
    ]


def causal_phase_validation_report(kinematics_csv: Path = DEFAULT_KINEMATICS_CSV, sample_count: int = OVERLAP_SAMPLES) -> dict[str, object]:
    contact, _ = load_contact_conditions(kinematics_csv, sample_count)
    _, meta = causal_stance_phase_from_contacts(contact[:, 0])
    return meta


def feature_causality_manifest() -> dict[str, object]:
    return {
        "raw_emg": {"causal": True, "source": "raw EMG samples in [t-500 ms, t)"},
        "engineered_emg": {
            "causal": True,
            "source": "rectified EMG, trailing moving average envelope, trailing RMS, backward difference slopes, bilateral differences/ratios",
            "window_support": "[t-W+1, t]",
            "centered_rolling_used": False,
            "filtfilt_used": False,
            "future_lookahead_used": False,
        },
        "contact_only": {"causal": True, "source": "causal_contact"},
        "causal_phase_only": {"causal": True, "source": ["causal_contact", "causal_phase"]},
        "emg_contact": {"causal": True, "source": ["raw/engineered EMG", "causal_contact"]},
        "emg_causal_phase": {"causal": True, "source": ["raw/engineered EMG", "causal_contact", "causal_phase"], "role": "main_deployable_input"},
        "oracle_phase_only": {"causal": False, "source": "offline oracle stance_phase_R", "role": "offline_upper_bound"},
        "emg_oracle_phase": {"causal": False, "source": ["raw/engineered EMG", "offline oracle stance_phase_R"], "role": "offline_upper_bound"},
    }


def load_segments(segment_csv: Path = DEFAULT_SEGMENT_CSV) -> pd.DataFrame:
    seg = pd.read_csv(segment_csv, encoding="utf-8-sig")
    seg = seg.copy()
    seg["fine_phase"] = seg["phase"].astype(str)
    seg["coarse_phase"] = seg["phase"].map(normalize_phase_name)
    seg["start_sample"] = pd.to_numeric(seg["emg_start_sample"], errors="coerce").astype(int)
    seg["end_sample"] = pd.to_numeric(seg["emg_end_sample"], errors="coerce").astype(int)
    seg["start_sec"] = seg["start_sample"] / EMG_FS
    seg["end_sec"] = (seg["end_sample"] + 1) / EMG_FS
    seg["duration_sec"] = seg["end_sec"] - seg["start_sec"]
    return seg


def build_sample_phase_labels(segments: pd.DataFrame, sample_count: int) -> tuple[np.ndarray, np.ndarray]:
    coarse = np.full(sample_count, "unknown", dtype=object)
    fine = np.full(sample_count, "unknown", dtype=object)
    for _, row in segments.iterrows():
        s = max(0, int(row["start_sample"]))
        e = min(sample_count - 1, int(row["end_sample"]))
        if e >= s:
            coarse[s : e + 1] = row["coarse_phase"]
            fine[s : e + 1] = row["fine_phase"]
    return coarse, fine


def causal_moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return x.astype(np.float32, copy=True)
    csum = np.cumsum(np.pad(x.astype(np.float64), (1, 0), mode="constant"))
    out = np.empty_like(x, dtype=np.float32)
    for i in range(len(x)):
        start = max(0, i - window + 1)
        out[i] = (csum[i + 1] - csum[start]) / (i - start + 1)
    return out


def causal_features(
    raw: np.ndarray,
    names: list[str],
    include_raw: bool = True,
    include_engineered: bool = True,
    include_slope: bool = True,
    include_bilateral: bool = True,
    envelope_ms: int = 50,
    rms_ms: int = 50,
    fs: int = EMG_FS,
) -> tuple[np.ndarray, list[str]]:
    blocks: list[np.ndarray] = []
    feature_names: list[str] = []
    if include_raw:
        blocks.append(raw.astype(np.float32))
        feature_names.extend([f"{name}__raw" for name in names])
    abs_raw = np.abs(raw).astype(np.float32)
    env_win = max(1, int(round(envelope_ms / 1000 * fs)))
    rms_win = max(1, int(round(rms_ms / 1000 * fs)))
    envelope = np.stack([causal_moving_average(ch, env_win) for ch in abs_raw], axis=0)
    rms = np.stack([np.sqrt(causal_moving_average(ch * ch, rms_win) + 1e-12) for ch in raw], axis=0)
    if include_engineered:
        blocks.extend([abs_raw, envelope, rms])
        for prefix in ["rectified", f"causal_envelope_{envelope_ms}ms", f"causal_rms_{rms_ms}ms"]:
            feature_names.extend([f"{name}__{prefix}" for name in names])
        if include_slope:
            env_slope = np.diff(envelope, prepend=envelope[:, :1], axis=1).astype(np.float32)
            rms_slope = np.diff(rms, prepend=rms[:, :1], axis=1).astype(np.float32)
            blocks.extend([env_slope, rms_slope])
            for prefix in ["causal_envelope_slope", "causal_rms_slope"]:
                feature_names.extend([f"{name}__{prefix}" for name in names])
        if include_bilateral and raw.shape[0] >= 4:
            eps = 1e-6
            right_env = envelope[0] + envelope[1]
            left_env = envelope[2] + envelope[3]
            right_rms = rms[0] + rms[1]
            left_rms = rms[2] + rms[3]
            bilateral = np.stack(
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
                axis=0,
            ).astype(np.float32)
            blocks.append(bilateral)
            feature_names.extend(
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
    if not blocks:
        return np.empty((0, raw.shape[1]), dtype=np.float32), []
    return np.concatenate(blocks, axis=0).astype(np.float32), feature_names


def feature_set_arrays(
    raw: np.ndarray,
    names: list[str],
    phase_cond: np.ndarray,
    phase_names: list[str],
    feature_set: str,
    oracle_phase_cond: np.ndarray | None = None,
    oracle_phase_names: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    aliases = {"phase_only": "causal_phase_only", "emg_full": "emg_causal_phase"}
    feature_set = aliases.get(feature_set, feature_set)
    contact = phase_cond[:, :3].T.astype(np.float32)
    if feature_set == "contact_only":
        return contact, phase_names[:3]
    if feature_set == "causal_phase_only":
        return phase_cond.T.astype(np.float32), phase_names
    if feature_set == "oracle_phase_only":
        if oracle_phase_cond is None or oracle_phase_names is None:
            raise ValueError("oracle_phase_only requires oracle phase conditions")
        return oracle_phase_cond.T.astype(np.float32), oracle_phase_names
    if feature_set == "raw_emg":
        return causal_features(raw, names, include_raw=True, include_engineered=False)  # type: ignore[return-value]
    if feature_set == "engineered_emg":
        return causal_features(raw, names, include_raw=False, include_engineered=True, include_slope=True, include_bilateral=True)
    if feature_set == "emg_contact":
        emg, emg_names = causal_features(raw, names, include_raw=True, include_engineered=True, include_slope=True, include_bilateral=True)
        return np.concatenate([emg, contact], axis=0), emg_names + phase_names[:3]
    if feature_set == "emg_causal_phase":
        emg, emg_names = causal_features(raw, names, include_raw=True, include_engineered=True, include_slope=True, include_bilateral=True)
        return np.concatenate([emg, phase_cond.T.astype(np.float32)], axis=0), emg_names + phase_names
    if feature_set == "emg_oracle_phase":
        if oracle_phase_cond is None or oracle_phase_names is None:
            raise ValueError("emg_oracle_phase requires oracle phase conditions")
        emg, emg_names = causal_features(raw, names, include_raw=True, include_engineered=True, include_slope=True, include_bilateral=True)
        return np.concatenate([emg, oracle_phase_cond.T.astype(np.float32)], axis=0), emg_names + oracle_phase_names
    if feature_set == "emg_no_bilateral":
        emg, emg_names = causal_features(raw, names, include_raw=True, include_engineered=True, include_slope=True, include_bilateral=False)
        return np.concatenate([emg, phase_cond.T.astype(np.float32)], axis=0), emg_names + phase_names
    if feature_set == "emg_no_slope":
        emg, emg_names = causal_features(raw, names, include_raw=True, include_engineered=True, include_slope=False, include_bilateral=True)
        return np.concatenate([emg, phase_cond.T.astype(np.float32)], axis=0), emg_names + phase_names
    raise ValueError(f"Unknown feature_set: {feature_set}")
