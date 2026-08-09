# -*- coding: utf-8 -*-
from __future__ import annotations

import subprocess
import sys
import os

import numpy as np
import pandas as pd
import sympy as sp

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None

import right_leg_true3d_common as c


PHYSIO_LOAD_SHARE = {
    # Single-leg 3D data cannot identify how the unmeasured trunk/pelvis load is
    # shared by joints. These explicit factors keep the model closed: leg-only
    # GRF is the self-consistent baseline, and only a limited fraction of the
    # unmeasured-body proxy load is admitted as joint-producing load.
    "hip_pitch": 0.05,
    "knee_pitch": 0.00,
    "ankle_pitch": 0.45,
    "hip_yaw": 0.00,
    "knee_yaw": 0.00,
    "ankle_yaw": 0.00,
}
EXTERNAL_LOAD_SCALE = float(os.environ.get("TORQUE_EXTERNAL_LOAD_SCALE", "1.0"))


def ensure_ik() -> None:
    if c.IK_CSV.exists():
        return
    subprocess.run(
        [sys.executable, str(c.BASE_DIR / "right_leg_true3d_dh_ik.py")],
        check=True,
        cwd=c.BASE_DIR,
    )


def build_abs3d_dynamics_functions():
    # Absolute segment orientations:
    # q = [thigh_yaw, thigh_pitch, shank_yaw, shank_pitch, foot_yaw, foot_pitch].
    # The final joint moments are converted from absolute generalized torques
    # to relative hip/knee/ankle moments by virtual work.
    q = sp.symbols("q0:6")
    qd = sp.symbols("qd0:6")
    qdd = sp.symbols("qdd0:6")
    L1, L2, L3 = sp.symbols("L1 L2 L3")
    m1, m2, m3 = sp.symbols("m1 m2 m3")
    c1, c2, c3 = sp.symbols("c1 c2 c3")
    I1, I2, I3 = sp.symbols("I1 I2 I3")
    g = sp.symbols("g")
    s_cop = sp.symbols("s_cop")
    Fx, Fy, Fz = sp.symbols("Fx Fy Fz")

    q_vec = sp.Matrix(q)
    qd_vec = sp.Matrix(qd)
    qdd_vec = sp.Matrix(qdd)

    def d(yaw, pitch):
        return sp.Matrix([sp.cos(yaw) * sp.cos(pitch), sp.sin(yaw) * sp.cos(pitch), sp.sin(pitch)])

    def ey(yaw):
        return sp.Matrix([-sp.sin(yaw), sp.cos(yaw), 0])

    z_axis = sp.Matrix([0, 0, 1])
    d1 = d(q[0], q[1])
    d2 = d(q[2], q[3])
    d3 = d(q[4], q[5])

    knee = L1 * d1
    ankle = knee + L2 * d2
    toe = ankle + L3 * d3
    p1 = c1 * L1 * d1
    p2 = knee + c2 * L2 * d2
    p3 = ankle + c3 * L3 * d3
    p_cop = ankle + s_cop * d3

    def velocity(p):
        return p.jacobian(q_vec) * qd_vec

    w1 = qd[0] * z_axis + qd[1] * ey(q[0])
    w2 = qd[2] * z_axis + qd[3] * ey(q[2])
    w3 = qd[4] * z_axis + qd[5] * ey(q[4])

    T = sp.Rational(1, 2) * m1 * (velocity(p1).T * velocity(p1))[0]
    T += sp.Rational(1, 2) * m2 * (velocity(p2).T * velocity(p2))[0]
    T += sp.Rational(1, 2) * m3 * (velocity(p3).T * velocity(p3))[0]
    T += sp.Rational(1, 2) * I1 * (w1.T * w1)[0]
    T += sp.Rational(1, 2) * I2 * (w2.T * w2)[0]
    T += sp.Rational(1, 2) * I3 * (w3.T * w3)[0]

    V = m1 * g * p1[2] + m2 * g * p2[2] + m3 * g * p3[2]

    dT_dqd = sp.Matrix([sp.diff(T, qdi) for qdi in qd_vec])
    dT_dq = sp.Matrix([sp.diff(T, qi) for qi in q_vec])
    dV_dq = sp.Matrix([sp.diff(V, qi) for qi in q_vec])
    tau_abs_int = dT_dqd.jacobian(q_vec) * qd_vec + dT_dqd.jacobian(qd_vec) * qdd_vec - dT_dq + dV_dq

    F = sp.Matrix([Fx, Fy, Fz])
    tau_abs_ext = p_cop.jacobian(q_vec).T * F

    args_tau = [
        q_vec,
        qd_vec,
        qdd_vec,
        sp.Matrix([L1, L2, L3]),
        sp.Matrix([m1, m2, m3]),
        sp.Matrix([c1, c2, c3]),
        sp.Matrix([I1, I2, I3]),
        g,
    ]
    args_ext = [q_vec, sp.Matrix([L1, L2, L3]), s_cop, sp.Matrix([Fx, Fy, Fz])]
    return (
        sp.lambdify(args_tau, tau_abs_int, modules="numpy"),
        sp.lambdify(args_ext, tau_abs_ext, modules="numpy"),
    )


TAU_ABS_FUNC, EXT_ABS_FUNC = build_abs3d_dynamics_functions()


def as_rows(raw: np.ndarray, dof: int) -> np.ndarray:
    arr = np.squeeze(np.asarray(raw, dtype=float))
    if arr.ndim == 1:
        return arr.reshape(1, dof)
    if arr.shape[0] == dof:
        return arr.T
    return arr


def eval_abs_internal(q: np.ndarray, qd: np.ndarray, qdd: np.ndarray, lengths: np.ndarray, c3: np.ndarray) -> np.ndarray:
    l1 = lengths[:, 0]
    l2 = lengths[:, 1]
    masses = np.array([c.M_THIGH, c.M_SHANK, c.M_FOOT + c.M_TOE], dtype=float)
    coms = np.vstack([np.full_like(l1, c.COM_THIGH), np.full_like(l1, c.COM_SHANK), c3])
    inertias = np.vstack(
        [
            c.M_THIGH * (c.K_THIGH * l1) ** 2,
            c.M_SHANK * (c.K_SHANK * l2) ** 2,
            (c.M_FOOT + c.M_TOE) * (c.K_FOOT * c.SHOE_LEN_M) ** 2 * np.ones_like(l1),
        ]
    )
    return as_rows(TAU_ABS_FUNC(q.T, qd.T, qdd.T, lengths.T, masses, coms, inertias, c.G), 6)


def eval_abs_external(q: np.ndarray, lengths: np.ndarray, s_cop: np.ndarray, force: np.ndarray, stance: np.ndarray) -> np.ndarray:
    out = np.zeros((len(q), 6), dtype=float)
    idx = np.where(stance)[0]
    if len(idx) == 0:
        return out
    out[idx] = as_rows(EXT_ABS_FUNC(q[idx].T, lengths[idx].T, s_cop[idx], force[idx].T), 6)
    return out


def absolute_to_relative_joint_tau(tau_abs: np.ndarray) -> dict[str, np.ndarray]:
    # For each orientation component, relative joint moment is accumulated
    # distally: M_ankle=tau_foot, M_knee=tau_shank+tau_foot,
    # M_hip=tau_thigh+tau_shank+tau_foot.
    hip_yaw = tau_abs[:, 0] + tau_abs[:, 2] + tau_abs[:, 4]
    hip_pitch = tau_abs[:, 1] + tau_abs[:, 3] + tau_abs[:, 5]
    knee_yaw = tau_abs[:, 2] + tau_abs[:, 4]
    knee_pitch = tau_abs[:, 3] + tau_abs[:, 5]
    ankle_yaw = tau_abs[:, 4]
    ankle_pitch = tau_abs[:, 5]
    return {
        "hip_yaw": hip_yaw,
        "hip_pitch": hip_pitch,
        "knee_yaw": knee_yaw,
        "knee_pitch": knee_pitch,
        "ankle_yaw": ankle_yaw,
        "ankle_pitch": ankle_pitch,
        "hip_magnitude": np.sqrt(hip_yaw**2 + hip_pitch**2),
        "knee_magnitude": np.sqrt(knee_yaw**2 + knee_pitch**2),
        "ankle_magnitude": np.sqrt(ankle_yaw**2 + ankle_pitch**2),
    }


def plot_torque(out: pd.DataFrame) -> None:
    if plt is None:
        print("matplotlib is not available; skipped plots.")
        return
    items = [
        ("tau_physio_hip_pitch_R_Nm", "Hip pitch"),
        ("tau_physio_knee_pitch_R_Nm", "Knee pitch"),
        ("tau_physio_ankle_pitch_R_Nm", "Ankle pitch"),
        ("tau_physio_hip_yaw_R_Nm", "Hip yaw"),
    ]
    t = out["timestamp"].values
    for path, scale, ylabel in [(c.TORQUE3D_PNG, 1.0, "N*m"), (c.TORQUE3D_NORM_PNG, 1.0 / c.TOTAL_MASS, "N*m/kg")]:
        fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
        for ax, (col, title) in zip(axes, items):
            ax.plot(t, out[col].values * scale, lw=0.9)
            ax.set_title(title)
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)
        axes[-1].set_xlabel("Time (s)")
        fig.tight_layout()
        fig.savefig(path, dpi=180)
        plt.close(fig)


def main() -> None:
    ensure_ik()
    df = pd.read_csv(c.IK_CSV)

    q_cols = [
        "q_abs_thigh_yaw_R_rad",
        "q_abs_thigh_pitch_R_rad",
        "q_abs_shank_yaw_R_rad",
        "q_abs_shank_pitch_R_rad",
        "q_abs_foot_yaw_R_rad",
        "q_abs_foot_pitch_R_rad",
    ]
    qd_cols = [col.replace("q_abs_", "qd_abs_").replace("_rad", "_rad_s") for col in q_cols]
    qdd_cols = [col.replace("q_abs_", "qdd_abs_").replace("_rad", "_rad_s2") for col in q_cols]
    q = df[q_cols].astype(float).values
    qd = df[qd_cols].astype(float).values
    qdd = df[qdd_cols].astype(float).values
    lengths = df[["L_abs_thigh_R_m", "L_abs_shank_R_m", "L_abs_ankle_to_toe_R_m"]].astype(float).values
    force = df[["GRF_R_x_N", "GRF_R_y_N", "GRF_R_z_N"]].astype(float).values
    force_leg_only = df[["GRF_leg_only_R_x_N", "GRF_leg_only_R_y_N", "GRF_leg_only_R_z_N"]].astype(float).values
    stance = df["stance_R"].astype(int).values == 1

    hind = df[["hindfoot_R_x_m", "hindfoot_R_y_m", "hindfoot_R_z_m"]].astype(float).values
    heel = df[["heel_R_x_m", "heel_R_y_m", "heel_R_z_m"]].astype(float).values
    toe = df[["toe_tip_R_x_m", "toe_tip_R_y_m", "toe_tip_R_z_m"]].astype(float).values
    cop = df[["COP_R_x_m", "COP_R_y_m", "COP_R_z_m"]].astype(float).values

    foot_vec = toe - hind
    foot_len = np.linalg.norm(foot_vec, axis=1) + 1e-9
    s_cop = np.sum((cop - hind) * foot_vec, axis=1) / foot_len
    s_heel = np.sum((heel - hind) * foot_vec, axis=1) / foot_len
    s_cop = np.clip(s_cop, s_heel, foot_len)

    foot_com = 0.5 * (heel + toe)
    c3 = np.sum((foot_com - hind) * foot_vec, axis=1) / (foot_len**2)
    c3 = np.clip(c3, -0.5, 1.2)

    tau_abs_int = eval_abs_internal(q, qd, qdd, lengths, c3)
    tau_abs_ext = eval_abs_external(q, lengths, s_cop, force, stance)
    tau_abs = tau_abs_int - tau_abs_ext
    tau_abs_ext_leg_only = eval_abs_external(q, lengths, s_cop, force_leg_only, stance)
    tau_abs_leg_only = tau_abs_int - tau_abs_ext_leg_only

    rel = absolute_to_relative_joint_tau(tau_abs)
    rel_int = absolute_to_relative_joint_tau(tau_abs_int)
    rel_ext = absolute_to_relative_joint_tau(tau_abs_ext)
    rel_leg_only = absolute_to_relative_joint_tau(tau_abs_leg_only)
    rel_ext_leg_only = absolute_to_relative_joint_tau(tau_abs_ext_leg_only)

    out = df.copy()
    out["COP_s_from_ankle_R_m"] = s_cop
    out["foot_com_fraction_from_ankle_R"] = c3
    abs_names = ["thigh_yaw", "thigh_pitch", "shank_yaw", "shank_pitch", "foot_yaw", "foot_pitch"]
    for j, name in enumerate(abs_names):
        out[f"tau_abs_int_{name}_R_Nm"] = tau_abs_int[:, j]
        out[f"tau_abs_ext_{name}_R_Nm"] = tau_abs_ext[:, j]
        out[f"tau_abs_{name}_R_Nm"] = tau_abs[:, j]
    for name, values in rel.items():
        out[f"tau_{name}_R_Nm"] = values
        out[f"tau_{name}_R_Nm_kg"] = values / c.TOTAL_MASS
        out[f"tau_int_{name}_R_Nm"] = rel_int[name]
        out[f"tau_ext_{name}_R_Nm"] = rel_ext[name]
        out[f"tau_legonly_{name}_R_Nm"] = rel_leg_only[name]
        out[f"tau_legonly_ext_{name}_R_Nm"] = rel_ext_leg_only[name]

    for name in ["hip_yaw", "hip_pitch", "knee_yaw", "knee_pitch", "ankle_yaw", "ankle_pitch"]:
        alpha = EXTERNAL_LOAD_SCALE * PHYSIO_LOAD_SHARE[name]
        leg = out[f"tau_legonly_{name}_R_Nm"].values
        full = out[f"tau_{name}_R_Nm"].values
        # Sign is converted to the same flexion/extension convention as the
        # old validated 2D torque output after right-leg mirror correction.
        physio = -(leg + alpha * (full - leg))
        out[f"tau_physio_{name}_R_Nm"] = physio
        out[f"tau_physio_{name}_R_Nm_kg"] = physio / c.TOTAL_MASS

    out["tau_physio_hip_magnitude_R_Nm"] = np.sqrt(
        out["tau_physio_hip_yaw_R_Nm"].values ** 2 + out["tau_physio_hip_pitch_R_Nm"].values ** 2
    )
    out["tau_physio_knee_magnitude_R_Nm"] = np.sqrt(
        out["tau_physio_knee_yaw_R_Nm"].values ** 2 + out["tau_physio_knee_pitch_R_Nm"].values ** 2
    )
    out["tau_physio_ankle_magnitude_R_Nm"] = np.sqrt(
        out["tau_physio_ankle_yaw_R_Nm"].values ** 2 + out["tau_physio_ankle_pitch_R_Nm"].values ** 2
    )

    out.to_csv(c.TORQUE3D_CSV, index=False, encoding="utf-8-sig")
    plot_torque(out)

    print(f"Saved: {c.TORQUE3D_CSV}")
    print(f"Saved plot: {c.TORQUE3D_PNG}")
    print(f"Saved normalized plot: {c.TORQUE3D_NORM_PNG}")
    print("Physiological proxy torque (main result):")
    for col in [
        "tau_physio_hip_pitch_R_Nm",
        "tau_physio_knee_pitch_R_Nm",
        "tau_physio_ankle_pitch_R_Nm",
        "tau_physio_hip_yaw_R_Nm",
    ]:
        v = out[col].values
        print(
            f"{col}: min={np.nanmin(v):.3f}, max={np.nanmax(v):.3f}, "
            f"p1={np.nanpercentile(v, 1):.3f}, p99={np.nanpercentile(v, 99):.3f}"
        )
    print("Full-body-proxy strict JTF diagnostics:")
    for col in ["tau_hip_pitch_R_Nm", "tau_knee_pitch_R_Nm", "tau_ankle_pitch_R_Nm", "tau_hip_yaw_R_Nm"]:
        v = out[col].values
        print(f"{col}: min={np.nanmin(v):.3f}, max={np.nanmax(v):.3f}")


if __name__ == "__main__":
    main()
