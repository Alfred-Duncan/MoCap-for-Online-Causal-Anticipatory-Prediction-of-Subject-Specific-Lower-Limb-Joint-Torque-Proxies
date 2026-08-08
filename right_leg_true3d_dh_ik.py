# -*- coding: utf-8 -*-
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd

import right_leg_true3d_common as c


def ensure_preprocess() -> None:
    if c.PREPROCESS_CSV.exists():
        return
    subprocess.run(
        [sys.executable, str(c.BASE_DIR / "right_leg_true3d_preprocess.py")],
        check=True,
        cwd=c.BASE_DIR,
    )


def read_points(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hip = df[["hip_R_x_m", "hip_R_y_m", "hip_R_z_m"]].astype(float).values
    knee = df[["knee_R_x_m", "knee_R_y_m", "knee_R_z_m"]].astype(float).values
    hind = df[["hindfoot_R_x_m", "hindfoot_R_y_m", "hindfoot_R_z_m"]].astype(float).values
    fore = df[["forefoot_R_x_m", "forefoot_R_y_m", "forefoot_R_z_m"]].astype(float).values
    toe = df[["toe_tip_R_x_m", "toe_tip_R_y_m", "toe_tip_R_z_m"]].astype(float).values
    return hip, knee, hind, fore, toe


def main() -> None:
    ensure_preprocess()
    df = pd.read_csv(c.PREPROCESS_CSV)
    t = c.sanitize_time(df["timestamp"].astype(float).values)
    hip, knee_meas, hind_meas, fore_meas, toe_meas = read_points(df)

    q, lengths = c.ik_analytic(hip, knee_meas, hind_meas, toe_meas)
    qd = c.derivative(q, t)
    qdd = c.derivative(qd, t)
    knee_fk, hind_fk, toe_fk = c.fk_points(hip, q, lengths)

    # Forefoot marker lies on the same rigid foot body. It is reconstructed
    # by its measured fraction along the hindfoot -> toe_tip direction.
    foot_vec = toe_meas - hind_meas
    fore_frac = np.sum((fore_meas - hind_meas) * foot_vec, axis=1) / (
        np.sum(foot_vec * foot_vec, axis=1) + 1e-9
    )
    fore_frac = np.clip(fore_frac, 0.0, 1.0)
    fore_fk = hind_fk + fore_frac[:, None] * (toe_fk - hind_fk)

    out = df.copy()
    out["q_hip_yaw_R_rad"] = q[:, 0]
    out["q_hip_pitch_R_rad"] = q[:, 1]
    out["q_knee_pitch_R_rad"] = q[:, 2]
    out["q_ankle_pitch_R_rad"] = q[:, 3]
    out["qd_hip_yaw_R_rad_s"] = qd[:, 0]
    out["qd_hip_pitch_R_rad_s"] = qd[:, 1]
    out["qd_knee_pitch_R_rad_s"] = qd[:, 2]
    out["qd_ankle_pitch_R_rad_s"] = qd[:, 3]
    out["qdd_hip_yaw_R_rad_s2"] = qdd[:, 0]
    out["qdd_hip_pitch_R_rad_s2"] = qdd[:, 1]
    out["qdd_knee_pitch_R_rad_s2"] = qdd[:, 2]
    out["qdd_ankle_pitch_R_rad_s2"] = qdd[:, 3]
    out["L_thigh_R_m"] = lengths[:, 0]
    out["L_shank_R_m"] = lengths[:, 1]
    out["L_ankle_to_toe_R_m"] = lengths[:, 2]
    out["forefoot_fraction_on_foot_R"] = fore_frac

    for name, arr in [
        ("fk_knee_R", knee_fk),
        ("fk_hindfoot_R", hind_fk),
        ("fk_forefoot_R", fore_fk),
        ("fk_toe_tip_R", toe_fk),
    ]:
        out[f"{name}_x_m"] = arr[:, 0]
        out[f"{name}_y_m"] = arr[:, 1]
        out[f"{name}_z_m"] = arr[:, 2]

    out["fk_error_knee_R_cm"] = c.point_error_cm(knee_fk, knee_meas)
    out["fk_error_hindfoot_R_cm"] = c.point_error_cm(hind_fk, hind_meas)
    out["fk_error_forefoot_R_cm"] = c.point_error_cm(fore_fk, fore_meas)
    out["fk_error_toe_tip_R_cm"] = c.point_error_cm(toe_fk, toe_meas)
    out["fk_error_max_R_cm"] = out[
        [
            "fk_error_knee_R_cm",
            "fk_error_hindfoot_R_cm",
            "fk_error_forefoot_R_cm",
            "fk_error_toe_tip_R_cm",
        ]
    ].max(axis=1)

    # Exact 3D segment-orientation model. Each rigid segment keeps its measured
    # 3D direction, so FK is geometrically closed for non-planar real data.
    segs = [knee_meas - hip, hind_meas - knee_meas, toe_meas - hind_meas]
    abs_q = np.zeros((len(df), 6), dtype=float)
    abs_lengths = np.zeros((len(df), 3), dtype=float)
    for j, v in enumerate(segs):
        yaw = np.arctan2(v[:, 1], v[:, 0] + 1e-9)
        horiz = np.sqrt(v[:, 0] ** 2 + v[:, 1] ** 2)
        pitch = np.arctan2(v[:, 2], horiz + 1e-9)
        abs_q[:, 2 * j] = np.unwrap(yaw)
        abs_q[:, 2 * j + 1] = np.unwrap(pitch)
        abs_lengths[:, j] = np.linalg.norm(v, axis=1)

    abs_q = c.smooth_array(abs_q, window=15)
    abs_qd = c.derivative(abs_q, t)
    abs_qdd = c.derivative(abs_qd, t)

    def dir_from_abs(yaw: np.ndarray, pitch: np.ndarray) -> np.ndarray:
        return np.stack(
            [
                np.cos(yaw) * np.cos(pitch),
                np.sin(yaw) * np.cos(pitch),
                np.sin(pitch),
            ],
            axis=1,
        )

    d1 = dir_from_abs(abs_q[:, 0], abs_q[:, 1])
    d2 = dir_from_abs(abs_q[:, 2], abs_q[:, 3])
    d3 = dir_from_abs(abs_q[:, 4], abs_q[:, 5])
    abs_fk_knee = hip + abs_lengths[:, 0:1] * d1
    abs_fk_hind = abs_fk_knee + abs_lengths[:, 1:2] * d2
    abs_fk_toe = abs_fk_hind + abs_lengths[:, 2:3] * d3
    abs_fk_fore = abs_fk_hind + fore_frac[:, None] * (abs_fk_toe - abs_fk_hind)

    abs_names = [
        "thigh_yaw",
        "thigh_pitch",
        "shank_yaw",
        "shank_pitch",
        "foot_yaw",
        "foot_pitch",
    ]
    for j, name in enumerate(abs_names):
        out[f"q_abs_{name}_R_rad"] = abs_q[:, j]
        out[f"qd_abs_{name}_R_rad_s"] = abs_qd[:, j]
        out[f"qdd_abs_{name}_R_rad_s2"] = abs_qdd[:, j]
    out["L_abs_thigh_R_m"] = abs_lengths[:, 0]
    out["L_abs_shank_R_m"] = abs_lengths[:, 1]
    out["L_abs_ankle_to_toe_R_m"] = abs_lengths[:, 2]
    for name, arr in [
        ("fk_abs_knee_R", abs_fk_knee),
        ("fk_abs_hindfoot_R", abs_fk_hind),
        ("fk_abs_forefoot_R", abs_fk_fore),
        ("fk_abs_toe_tip_R", abs_fk_toe),
    ]:
        out[f"{name}_x_m"] = arr[:, 0]
        out[f"{name}_y_m"] = arr[:, 1]
        out[f"{name}_z_m"] = arr[:, 2]
    out["fk_abs_error_knee_R_cm"] = c.point_error_cm(abs_fk_knee, knee_meas)
    out["fk_abs_error_hindfoot_R_cm"] = c.point_error_cm(abs_fk_hind, hind_meas)
    out["fk_abs_error_forefoot_R_cm"] = c.point_error_cm(abs_fk_fore, fore_meas)
    out["fk_abs_error_toe_tip_R_cm"] = c.point_error_cm(abs_fk_toe, toe_meas)
    out["fk_abs_error_max_R_cm"] = out[
        [
            "fk_abs_error_knee_R_cm",
            "fk_abs_error_hindfoot_R_cm",
            "fk_abs_error_forefoot_R_cm",
            "fk_abs_error_toe_tip_R_cm",
        ]
    ].max(axis=1)

    out.to_csv(c.IK_CSV, index=False, encoding="utf-8-sig")
    print(f"Saved: {c.IK_CSV}")
    for col in [
        "fk_error_knee_R_cm",
        "fk_error_hindfoot_R_cm",
        "fk_error_forefoot_R_cm",
        "fk_error_toe_tip_R_cm",
        "fk_error_max_R_cm",
    ]:
        v = out[col].values
        print(
            f"{col}: mean={np.mean(v):.3f}, p95={np.percentile(v, 95):.3f}, max={np.max(v):.3f}"
        )
    print("Exact 3D absolute-orientation FK:")
    for col in [
        "fk_abs_error_knee_R_cm",
        "fk_abs_error_hindfoot_R_cm",
        "fk_abs_error_forefoot_R_cm",
        "fk_abs_error_toe_tip_R_cm",
        "fk_abs_error_max_R_cm",
    ]:
        v = out[col].values
        print(
            f"{col}: mean={np.mean(v):.3f}, p95={np.percentile(v, 95):.3f}, max={np.max(v):.3f}"
        )


if __name__ == "__main__":
    main()
