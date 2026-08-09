# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path
import os

import numpy as np
import pandas as pd

try:
    from scipy.signal import savgol_filter
except ImportError:  # pragma: no cover
    savgol_filter = None


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
INPUT_CSV = (
    PROJECT_DIR
    /
    Path("sam2_workflow")
    / "tracking_results_sam2_markers_merged"
    / "paired_subset_20260504_135636"
    / "approx_3d_right_leg"
    / "approx_3d_right_leg_filled.csv"
)
PREPROCESS_CSV = INPUT_CSV.with_name("approx_3d_right_leg_true3d_preprocess.csv")
IK_CSV = INPUT_CSV.with_name("approx_3d_right_leg_true3d_dh_ik.csv")
TORQUE3D_CSV = INPUT_CSV.with_name("approx_3d_right_leg_true3d_lagrange_jtf_torque.csv")
TORQUE3D_PNG = INPUT_CSV.with_name("approx_3d_right_leg_true3d_lagrange_jtf_torque.png")
TORQUE3D_NORM_PNG = INPUT_CSV.with_name("approx_3d_right_leg_true3d_lagrange_jtf_torque_nm_per_kg.png")

FPS = 60.0
TOTAL_MASS = 60.0 * float(os.environ.get("TORQUE_REFERENCE_MASS_SCALE", "1.0"))
G = 9.81

SEGMENT_MASS_SCALE = float(os.environ.get("TORQUE_SEGMENT_MASS_FRACTION_SCALE", "1.0"))
M_THIGH = 0.10 * SEGMENT_MASS_SCALE * TOTAL_MASS
M_SHANK = 0.0465 * SEGMENT_MASS_SCALE * TOTAL_MASS
M_FOOT = 0.0145 * SEGMENT_MASS_SCALE * TOTAL_MASS
M_TOE = 0.0030 * SEGMENT_MASS_SCALE * TOTAL_MASS
M_RIGHT_LEG = M_THIGH + M_SHANK + M_FOOT + M_TOE
M_UNMEASURED_BODY = TOTAL_MASS - M_RIGHT_LEG

SEGMENT_COM_SCALE = float(os.environ.get("TORQUE_SEGMENT_COM_FRACTION_SCALE", "1.0"))
COM_THIGH = 0.433 * SEGMENT_COM_SCALE
COM_SHANK = 0.433 * SEGMENT_COM_SCALE
COM_FOOT_FROM_ANKLE = 0.50 * SEGMENT_COM_SCALE
COM_TOE = 0.50 * SEGMENT_COM_SCALE
UNMEASURED_BODY_COM_HEIGHT_M = 0.225 * float(os.environ.get("TORQUE_UNMEASURED_BODY_COM_HEIGHT_SCALE", "1.0"))

K_THIGH = 0.323
K_SHANK = 0.302
K_FOOT = 0.475

SHOE_LEN_M = 0.230
HEEL_EXTRA_RATIO = 0.12
FORE_EXTRA_RATIO = 0.25
CONTACT_THRESHOLD_SCALE = float(os.environ.get("TORQUE_CONTACT_THRESHOLD_SCALE", "1.0"))
CONTACT_FORE_Z_M = 0.04 * CONTACT_THRESHOLD_SCALE
CONTACT_REAR_Z_M = 0.08 * CONTACT_THRESHOLD_SCALE

ENABLE_SMOOTH = True
SMOOTH_WINDOW = 31
SMOOTH_POLY = 3
MIN_STANCE_FRAMES = 8


def sanitize_time(t: np.ndarray) -> np.ndarray:
    out = t.astype(float).copy()
    for i in range(1, len(out)):
        if out[i] <= out[i - 1]:
            out[i] = out[i - 1] + 1.0 / FPS
    return out


def smooth_array(x: np.ndarray, window: int = SMOOTH_WINDOW) -> np.ndarray:
    if not ENABLE_SMOOTH or savgol_filter is None or len(x) < 5:
        return x
    w = min(window, len(x) if len(x) % 2 == 1 else len(x) - 1)
    if w < 5:
        return x
    p = min(SMOOTH_POLY, w - 1)
    y = x.copy()
    if y.ndim == 1:
        return savgol_filter(y, window_length=w, polyorder=p, mode="interp")
    for j in range(y.shape[1]):
        y[:, j] = savgol_filter(y[:, j], window_length=w, polyorder=p, mode="interp")
    return y


def derivative(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.gradient(x, sanitize_time(t), axis=0, edge_order=1)


def read_point_m(df: pd.DataFrame, prefix: str) -> np.ndarray:
    cols = [f"{prefix}_X_mm", f"{prefix}_Y_mm", f"{prefix}_Z_mm"]
    return df[cols].astype(float).values / 1000.0


def mirror_to_old_dynamics_axes(p: np.ndarray) -> np.ndarray:
    out = p.copy()
    out[:, 0] *= -1.0
    out[:, 1] *= -1.0
    return out


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=1)
    out = np.zeros_like(v)
    ok = n > 1e-9
    out[ok] = v[ok] / n[ok, None]
    return out


def extend_foot(hind: np.ndarray, fore: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    u = unit(fore - hind)
    cd_len = np.linalg.norm(fore - hind, axis=1)
    extra = np.maximum(SHOE_LEN_M - cd_len, 0.0)
    total_ratio = HEEL_EXTRA_RATIO + FORE_EXTRA_RATIO
    heel_offset = extra * (HEEL_EXTRA_RATIO / total_ratio)
    fore_offset = extra * (FORE_EXTRA_RATIO / total_ratio)
    heel = hind - heel_offset[:, None] * u
    toe_tip = fore + fore_offset[:, None] * u
    return heel, toe_tip, heel_offset, fore_offset


def fill_short_gaps(mask: np.ndarray, max_gap: int = 5) -> np.ndarray:
    out = mask.copy()
    n = len(out)
    i = 0
    while i < n:
        if out[i]:
            i += 1
            continue
        start = i
        while i < n and not out[i]:
            i += 1
        end = i
        if start > 0 and end < n and (end - start) <= max_gap:
            out[start:end] = True
    return out


def remove_short_true_runs(mask: np.ndarray, min_len: int = MIN_STANCE_FRAMES) -> np.ndarray:
    out = mask.copy()
    n = len(out)
    i = 0
    while i < n:
        if not out[i]:
            i += 1
            continue
        start = i
        while i < n and out[i]:
            i += 1
        if i - start < min_len:
            out[start:i] = False
    return out


def detect_stance(hind: np.ndarray, fore: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rear_contact = hind[:, 2] <= CONTACT_REAR_Z_M
    fore_contact = fore[:, 2] <= CONTACT_FORE_Z_M
    stance = rear_contact | fore_contact
    stance = fill_short_gaps(stance, max_gap=5)
    stance = remove_short_true_runs(stance, min_len=MIN_STANCE_FRAMES)
    rear_contact &= stance
    fore_contact &= stance
    return stance, rear_contact, fore_contact


def phase_ratio_from_stance(stance: np.ndarray) -> np.ndarray:
    phase = np.zeros(len(stance), dtype=float)
    i = 0
    while i < len(stance):
        if not stance[i]:
            i += 1
            continue
        start = i
        while i < len(stance) and stance[i]:
            i += 1
        end = i - 1
        if end > start:
            phase[start : end + 1] = np.linspace(0.0, 1.0, end - start + 1)
    return phase


def compute_cop(
    hind: np.ndarray,
    fore: np.ndarray,
    phase: np.ndarray,
    rear_contact: np.ndarray,
    fore_contact: np.ndarray,
) -> np.ndarray:
    u = unit(fore - hind)
    cd_len = np.linalg.norm(fore - hind, axis=1)
    extra = np.maximum(SHOE_LEN_M - cd_len, 0.0)
    total_ratio = HEEL_EXTRA_RATIO + FORE_EXTRA_RATIO
    heel_offset = extra * (HEEL_EXTRA_RATIO / total_ratio)
    fore_offset = extra * (FORE_EXTRA_RATIO / total_ratio)
    heel = hind - heel_offset[:, None] * u
    mid = 0.5 * (hind + fore)
    fore_ext = fore + fore_offset[:, None] * u

    cop = np.empty_like(hind)
    for i, s in enumerate(phase):
        if rear_contact[i] and not fore_contact[i]:
            cop[i] = heel[i]
        elif fore_contact[i] and not rear_contact[i]:
            cop[i] = fore_ext[i]
        elif s < 0.33:
            cop[i] = heel[i] + (mid[i] - heel[i]) * (s / 0.33)
        elif s < 0.66:
            cop[i] = mid[i] + (fore_ext[i] - mid[i]) * ((s - 0.33) / 0.33)
        else:
            cop[i] = fore_ext[i]
    return cop


def compute_newton_grf(
    t: np.ndarray,
    hip: np.ndarray,
    knee: np.ndarray,
    hind: np.ndarray,
    fore: np.ndarray,
    toe_tip: np.ndarray,
    stance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    com_thigh = smooth_array(hip + COM_THIGH * (knee - hip))
    com_shank = smooth_array(knee + COM_SHANK * (hind - knee))
    com_foot = smooth_array(hind + COM_FOOT_FROM_ANKLE * (toe_tip - hind))
    com_toe = smooth_array(fore + COM_TOE * (toe_tip - fore))
    com_unmeasured = smooth_array(hip + np.array([0.0, 0.0, UNMEASURED_BODY_COM_HEIGHT_M]))

    gvec = np.array([0.0, 0.0, -G], dtype=float)

    def residual_force(com: np.ndarray, mass: float) -> np.ndarray:
        acc = derivative(derivative(com, t), t)
        return mass * (acc - gvec[None, :])

    r_thigh = residual_force(com_thigh, M_THIGH)
    r_shank = residual_force(com_shank, M_SHANK)
    r_foot = residual_force(com_foot, M_FOOT)
    r_toe = residual_force(com_toe, M_TOE)
    r_unmeasured = residual_force(com_unmeasured, M_UNMEASURED_BODY)

    grf_leg_only = r_thigh + r_shank + r_foot + r_toe
    grf = grf_leg_only + r_unmeasured
    grf[~stance] = 0.0
    grf_leg_only[~stance] = 0.0
    return grf, grf_leg_only


def local_axes(yaw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ex = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], axis=1)
    ey = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)], axis=1)
    ez = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=float), (len(yaw), 1))
    return ex, ey, ez


def segment_dir(yaw: np.ndarray, theta: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            np.cos(yaw) * np.cos(theta),
            np.sin(yaw) * np.cos(theta),
            np.sin(theta),
        ],
        axis=1,
    )


def fit_sagittal_yaw(segments: list[np.ndarray], weights: list[float] | None = None) -> np.ndarray:
    if weights is None:
        weights = [1.0] * len(segments)
    n = len(segments[0])
    yaw = np.zeros(n, dtype=float)
    for i in range(n):
        S = np.zeros((2, 2), dtype=float)
        for v, w in zip(segments, weights):
            h = v[i, :2]
            nh = float(np.linalg.norm(h))
            if nh < 1e-9:
                continue
            hu = h / nh
            S += w * np.outer(hu, hu)
        vals, vecs = np.linalg.eigh(S)
        axis = vecs[:, int(np.argmax(vals))]
        if i > 0:
            prev = np.array([np.cos(yaw[i - 1]), np.sin(yaw[i - 1])])
            if float(np.dot(axis, prev)) < 0.0:
                axis *= -1.0
        yaw[i] = np.arctan2(axis[1], axis[0])
    return smooth_array(np.unwrap(yaw), window=SMOOTH_WINDOW)


def ik_analytic(
    hip: np.ndarray,
    knee: np.ndarray,
    hind: np.ndarray,
    toe_tip: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    thigh = knee - hip
    shank = hind - knee
    foot = toe_tip - hind
    yaw = fit_sagittal_yaw([thigh, shank, foot], weights=[2.0, 2.0, 1.0])
    ex, _, _ = local_axes(yaw)

    def pitch(v: np.ndarray) -> np.ndarray:
        x_local = np.sum(v * ex, axis=1)
        return np.arctan2(v[:, 2], x_local + 1e-9)

    th1 = pitch(thigh)
    th2 = pitch(shank)
    th3 = pitch(foot)
    q = np.stack([yaw, th1, th2 - th1, th3 - th2], axis=1)
    q = np.unwrap(q, axis=0)
    q = smooth_array(q, window=SMOOTH_WINDOW)

    lengths = np.stack(
        [
            np.linalg.norm(thigh, axis=1),
            np.linalg.norm(shank, axis=1),
            np.linalg.norm(foot, axis=1),
        ],
        axis=1,
    )
    return q, lengths


def fk_points(
    hip: np.ndarray,
    q: np.ndarray,
    lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yaw = q[:, 0]
    th1 = q[:, 1]
    th2 = q[:, 1] + q[:, 2]
    th3 = q[:, 1] + q[:, 2] + q[:, 3]
    d1 = segment_dir(yaw, th1)
    d2 = segment_dir(yaw, th2)
    d3 = segment_dir(yaw, th3)
    knee = hip + lengths[:, 0:1] * d1
    hind = knee + lengths[:, 1:2] * d2
    toe = hind + lengths[:, 2:3] * d3
    return knee, hind, toe


def point_error_cm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a - b, axis=1) * 100.0
