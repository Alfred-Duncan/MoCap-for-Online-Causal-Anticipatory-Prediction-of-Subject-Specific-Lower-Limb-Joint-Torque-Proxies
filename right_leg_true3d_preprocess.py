# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np
import pandas as pd

import right_leg_true3d_common as c


def main() -> None:
    df = pd.read_csv(c.INPUT_CSV)
    t = c.sanitize_time(df["common_frame_idx"].astype(float).values / c.FPS)

    hip = c.smooth_array(c.mirror_to_old_dynamics_axes(c.read_point_m(df, "A")))
    knee = c.smooth_array(c.mirror_to_old_dynamics_axes(c.read_point_m(df, "B")))
    hind = c.smooth_array(c.mirror_to_old_dynamics_axes(c.read_point_m(df, "C")))
    fore = c.smooth_array(c.mirror_to_old_dynamics_axes(c.read_point_m(df, "D")))
    heel, toe_tip, heel_offset, fore_offset = c.extend_foot(hind, fore)

    stance, rear_contact, fore_contact = c.detect_stance(hind, fore)
    phase = c.phase_ratio_from_stance(stance)
    cop = c.compute_cop(hind, fore, phase, rear_contact, fore_contact)
    grf, grf_leg_only = c.compute_newton_grf(t, hip, knee, hind, fore, toe_tip, stance)

    out = pd.DataFrame(
        {
            "common_frame_idx": df["common_frame_idx"].values,
            "front_frame_idx": df["front_frame_idx"].values,
            "side_frame_idx": df["side_frame_idx"].values,
            "timestamp": t,
            "stance_R": stance.astype(int),
            "rear_contact_R": rear_contact.astype(int),
            "fore_contact_R": fore_contact.astype(int),
            "stance_phase_R": phase,
            "heel_offset_R_m": heel_offset,
            "fore_offset_R_m": fore_offset,
            "hip_R_x_m": hip[:, 0],
            "hip_R_y_m": hip[:, 1],
            "hip_R_z_m": hip[:, 2],
            "knee_R_x_m": knee[:, 0],
            "knee_R_y_m": knee[:, 1],
            "knee_R_z_m": knee[:, 2],
            "hindfoot_R_x_m": hind[:, 0],
            "hindfoot_R_y_m": hind[:, 1],
            "hindfoot_R_z_m": hind[:, 2],
            "forefoot_R_x_m": fore[:, 0],
            "forefoot_R_y_m": fore[:, 1],
            "forefoot_R_z_m": fore[:, 2],
            "heel_R_x_m": heel[:, 0],
            "heel_R_y_m": heel[:, 1],
            "heel_R_z_m": heel[:, 2],
            "toe_tip_R_x_m": toe_tip[:, 0],
            "toe_tip_R_y_m": toe_tip[:, 1],
            "toe_tip_R_z_m": toe_tip[:, 2],
            "COP_R_x_m": cop[:, 0],
            "COP_R_y_m": cop[:, 1],
            "COP_R_z_m": cop[:, 2],
            "GRF_R_x_N": grf[:, 0],
            "GRF_R_y_N": grf[:, 1],
            "GRF_R_z_N": grf[:, 2],
            "GRF_leg_only_R_x_N": grf_leg_only[:, 0],
            "GRF_leg_only_R_y_N": grf_leg_only[:, 1],
            "GRF_leg_only_R_z_N": grf_leg_only[:, 2],
        }
    )
    out.to_csv(c.PREPROCESS_CSV, index=False, encoding="utf-8-sig")

    print(f"Saved: {c.PREPROCESS_CSV}")
    print(f"Rows: {len(out)}")
    print(f"Stance frames: {int(stance.sum())}/{len(stance)}")
    for col in ["GRF_R_x_N", "GRF_R_y_N", "GRF_R_z_N"]:
        v = out[col].values
        print(f"{col}: min={np.min(v):.3f}, max={np.max(v):.3f}")


if __name__ == "__main__":
    main()

