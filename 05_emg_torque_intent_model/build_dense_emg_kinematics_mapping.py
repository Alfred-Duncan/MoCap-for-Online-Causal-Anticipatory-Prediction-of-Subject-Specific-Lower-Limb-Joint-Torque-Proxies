from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_ROOT = Path(__file__).resolve().parent


def find_project_root() -> Path:
    candidates = [
        SCRIPT_ROOT.parent,
        SCRIPT_ROOT.parent.parent,
        SCRIPT_ROOT.parent.parent.parent,
    ]
    for candidate in candidates:
        if (candidate / "sam2_workflow").exists() and (candidate / "电信号").exists():
            return candidate
    return SCRIPT_ROOT.parent


DEFAULT_ROOT = find_project_root()
DEFAULT_KINEMATICS_CSV = (
    DEFAULT_ROOT
    / "sam2_workflow"
    / "tracking_results_sam2_markers_merged"
    / "paired_subset_20260504_135636"
    / "approx_3d_right_leg"
    / "approx_3d_right_leg_filled.csv"
)
DEFAULT_CLIP_MANIFEST = (
    DEFAULT_ROOT
    / "压缩视频"
    / "正面_motion_segments_clip_manifest.csv"
)
DEFAULT_OUTPUT_DIR = SCRIPT_ROOT


MARKERS = ["A", "B", "C", "D"]
AXES = ["X", "Y", "Z"]


def normalize_phase_name(phase: str) -> str:
    return str(phase).split(" @ ", 1)[0]


def add_kinematic_derivatives(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    result = df.copy()
    for marker in MARKERS:
        for axis in AXES:
            coord_col = f"{marker}_{axis}_mm"
            values = result[coord_col].to_numpy(dtype=float)

            velocity_mm_s = np.zeros_like(values, dtype=float)
            if values.size > 1:
                velocity_mm_s[1:] = np.diff(values) * fps
                velocity_mm_s[0] = velocity_mm_s[1]
            result[f"{marker}_{axis}_velocity_mm_s"] = velocity_mm_s
            result[f"{marker}_{axis}_velocity_km_h"] = velocity_mm_s * 0.0036

            acceleration_m_s2 = np.zeros_like(values, dtype=float)
            if values.size > 1:
                acceleration_m_s2[1:] = np.diff(velocity_mm_s) * fps / 1000.0
                acceleration_m_s2[0] = acceleration_m_s2[1]
            result[f"{marker}_{axis}_acceleration_m_s2"] = acceleration_m_s2

    c_x = result["C_X_velocity_km_h"].to_numpy(dtype=float)
    d_x = result["D_X_velocity_km_h"].to_numpy(dtype=float)
    result["foot_x_velocity_km_h"] = (c_x + d_x) / 2.0
    result["foot_x_acceleration_km_h_s"] = np.gradient(result["foot_x_velocity_km_h"].to_numpy(dtype=float), 1.0 / fps)

    c_speed = np.sqrt(
        result["C_X_velocity_km_h"] ** 2
        + result["C_Y_velocity_km_h"] ** 2
        + result["C_Z_velocity_km_h"] ** 2
    )
    d_speed = np.sqrt(
        result["D_X_velocity_km_h"] ** 2
        + result["D_Y_velocity_km_h"] ** 2
        + result["D_Z_velocity_km_h"] ** 2
    )
    result["foot_3d_speed_km_h"] = (c_speed + d_speed) / 2.0
    return result


def build_frame_mapping(
    kin: pd.DataFrame,
    manifest: pd.DataFrame,
    kin_start_frame: int,
    kin_end_frame: int,
    kin_fps: float,
    emg_fs: float,
) -> pd.DataFrame:
    frames = kin[
        (kin["common_frame_idx"] >= kin_start_frame)
        & (kin["common_frame_idx"] <= kin_end_frame)
    ].copy()
    frames["emg_start_sample"] = np.floor(
        (frames["common_frame_idx"] - kin_start_frame) / kin_fps * emg_fs
    ).astype(int)
    frames["emg_end_sample"] = np.floor(
        (frames["common_frame_idx"] + 1 - kin_start_frame) / kin_fps * emg_fs
    ).astype(int) - 1
    frames.loc[frames.index[-1], "emg_end_sample"] = int(
        round((kin_end_frame - kin_start_frame) / kin_fps * emg_fs)
    ) - 1

    frames["phase"] = ""
    frames["phase_base"] = ""
    for row in manifest.itertuples(index=False):
        start = max(int(getattr(row, "kin_overlap_start_frame", getattr(row, "start_frame"))), kin_start_frame)
        end = min(int(getattr(row, "kin_overlap_end_frame", getattr(row, "end_frame"))), kin_end_frame)
        mask = (frames["common_frame_idx"] >= start) & (frames["common_frame_idx"] <= end)
        phase = str(getattr(row, "phase"))
        frames.loc[mask, "phase"] = phase
        frames.loc[mask, "phase_base"] = normalize_phase_name(phase)
    return frames


def build_sample_mapping(
    kin: pd.DataFrame,
    manifest: pd.DataFrame,
    kin_start_frame: int,
    kin_end_frame: int,
    kin_fps: float,
    emg_fs: float,
) -> pd.DataFrame:
    n_samples = int(round((kin_end_frame - kin_start_frame) / kin_fps * emg_fs))
    emg_sample = np.arange(n_samples, dtype=int)
    emg_time_s = emg_sample / emg_fs
    frame_float = kin_start_frame + emg_time_s * kin_fps

    out = pd.DataFrame(
        {
            "emg_sample": emg_sample,
            "emg_time_s": emg_time_s,
            "kinematic_frame_float": frame_float,
            "kinematic_frame_nearest": np.rint(frame_float).astype(int).clip(kin_start_frame, kin_end_frame),
        }
    )

    frame_axis = kin["common_frame_idx"].to_numpy(dtype=float)
    interp_cols = [
        col
        for col in kin.columns
        if (
            col.endswith("_mm")
            or col.endswith("_velocity_km_h")
            or col.endswith("_acceleration_m_s2")
            or col in {"foot_x_velocity_km_h", "foot_x_acceleration_km_h_s", "foot_3d_speed_km_h"}
        )
    ]
    for col in interp_cols:
        out[col] = np.interp(frame_float, frame_axis, kin[col].to_numpy(dtype=float))

    out["phase"] = ""
    out["phase_base"] = ""
    for row in manifest.itertuples(index=False):
        if hasattr(row, "emg_start_sample") and hasattr(row, "emg_end_sample"):
            start = max(0, int(getattr(row, "emg_start_sample")))
            end = min(n_samples - 1, int(getattr(row, "emg_end_sample")))
        else:
            start_frame = max(kin_start_frame, int(getattr(row, "start_frame")))
            end_frame = min(kin_end_frame, int(getattr(row, "end_frame")))
            start = int(round((start_frame - kin_start_frame) / kin_fps * emg_fs))
            end = int(round((end_frame + 1 - kin_start_frame) / kin_fps * emg_fs)) - 1
        phase = str(getattr(row, "phase"))
        out.loc[start:end, "phase"] = phase
        out.loc[start:end, "phase_base"] = normalize_phase_name(phase)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build dense EMG-to-kinematics mapping tables.")
    parser.add_argument("--kinematics-csv", type=Path, default=DEFAULT_KINEMATICS_CSV)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_CLIP_MANIFEST)
    parser.add_argument("--kin-start-frame", type=int, default=493)
    parser.add_argument("--kin-end-frame", type=int, default=18880)
    parser.add_argument("--kin-fps", type=float, default=60.0)
    parser.add_argument("--emg-fs", type=float, default=1000.0)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    kin = pd.read_csv(args.kinematics_csv, encoding="utf-8-sig")
    if "common_frame_idx" not in kin.columns:
        kin.insert(0, "common_frame_idx", np.arange(len(kin), dtype=int))
    kin = add_kinematic_derivatives(kin, args.kin_fps)
    manifest = pd.read_csv(args.manifest, encoding="utf-8-sig")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame_map = build_frame_mapping(
        kin,
        manifest,
        args.kin_start_frame,
        args.kin_end_frame,
        args.kin_fps,
        args.emg_fs,
    )
    sample_map = build_sample_mapping(
        kin,
        manifest,
        args.kin_start_frame,
        args.kin_end_frame,
        args.kin_fps,
        args.emg_fs,
    )

    frame_path = args.output_dir / "emg_kinematics_frame_mapping.csv"
    sample_path = args.output_dir / "emg_kinematics_dense_by_sample.csv"
    frame_map.to_csv(frame_path, index=False, encoding="utf-8-sig")
    sample_map.to_csv(sample_path, index=False, encoding="utf-8-sig")

    print(f"Saved frame mapping: {frame_path}")
    print(f"Saved dense sample mapping: {sample_path}")
    print(f"Frames: {len(frame_map)}")
    print(f"EMG samples: {len(sample_map)}")
    print(
        sample_map[
            [
                "emg_sample",
                "kinematic_frame_float",
                "phase_base",
                "foot_x_velocity_km_h",
                "foot_x_acceleration_km_h_s",
                "foot_3d_speed_km_h",
            ]
        ].head().to_string(index=False)
    )


if __name__ == "__main__":
    main()
