from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


# Right-leg treadmill calibration data.
SIDE_A_Z_MM = 890.0
SIDE_B_Z_MM = 450.0
SIDE_C_Z_MM = 70.0
SIDE_D_Z_MM = 20.0
SIDE_CD_MM = 100.0
SIDE_SHOE_LENGTH_MM = 230.0

FRONT_A_Z_MM = 890.0
FRONT_B_Z_MM = 440.0
FRONT_C_Z_MM = 70.0
FRONT_D_Z_MM = 10.0


def fit_vertical_scale(origin_y: float, point_y: np.ndarray, target_z_mm: np.ndarray) -> float:
    pixel_heights = origin_y - point_y
    denom = float(np.dot(pixel_heights, pixel_heights))
    if denom < 1e-9:
        raise ValueError("vertical calibration denominator is too small")
    return float(np.dot(pixel_heights, target_z_mm) / denom)


def safe_horizontal_scale(pixel_delta: float, world_delta: float, fallback: float) -> float:
    if abs(pixel_delta) < 1e-6:
        return fallback
    return world_delta / abs(pixel_delta)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fuse treadmill right-leg front/side mask centers into 3D coordinates.")
    parser.add_argument(
        "--subset-dir",
        default=r"E:\Alfred\Desktop\新学期动力学任务\跑步机测试\sam2_workflow\tracking_results_sam2_markers_merged\paired_subset_20260504_135636",
    )
    parser.add_argument("--front-origin-json", required=True)
    parser.add_argument("--side-origin-json", required=True)
    parser.add_argument("--output-subdir", default="approx_3d_right_leg")
    args = parser.parse_args()

    subset_dir = Path(args.subset_dir)
    output_dir = subset_dir / args.output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)

    front_csv = subset_dir / "front_mask_centers.csv"
    side_csv = subset_dir / "side_mask_centers.csv"
    if not front_csv.exists() or not side_csv.exists():
        raise FileNotFoundError("front_mask_centers.csv or side_mask_centers.csv not found")

    front_origin = json.loads(Path(args.front_origin_json).read_text(encoding="utf-8"))
    side_origin = json.loads(Path(args.side_origin_json).read_text(encoding="utf-8"))
    front_origin_x = float(front_origin["origin_x"])
    front_origin_y = float(front_origin["origin_y"])
    side_origin_x = float(side_origin["origin_x"])
    side_origin_y = float(side_origin["origin_y"])

    front = pd.read_csv(front_csv).sort_values("frame_idx").reset_index(drop=True)
    side = pd.read_csv(side_csv).sort_values("frame_idx").reset_index(drop=True)

    count = min(len(front), len(side))
    front = front.iloc[:count].copy()
    side = side.iloc[:count].copy()

    # Current extracted CSV uses lace_front for front C and heel_side for side C.
    # We keep the geometric slot name C while preserving source metadata in summary.
    side_c_x_col = "heel_side_x"
    side_c_y_col = "heel_side_y"
    front_c_x_col = "lace_front_x"
    front_c_y_col = "lace_front_y"

    front_row0 = front.iloc[0]
    side_row0 = side.iloc[0]

    side_z_targets = np.array([SIDE_A_Z_MM, SIDE_B_Z_MM, SIDE_C_Z_MM, SIDE_D_Z_MM], dtype=float)
    side_z_points = np.array(
        [
            side_row0["hip_side_y"],
            side_row0["knee_side_y"],
            side_row0[side_c_y_col],
            side_row0["toe_side_y"],
        ],
        dtype=float,
    )
    side_z_scale_mm_per_px = fit_vertical_scale(side_origin_y, side_z_points, side_z_targets)

    front_z_targets = np.array([FRONT_A_Z_MM, FRONT_B_Z_MM, FRONT_C_Z_MM, FRONT_D_Z_MM], dtype=float)
    front_z_points = np.array(
        [
            front_row0["hip_front_y"],
            front_row0["knee_front_y"],
            front_row0[front_c_y_col],
            front_row0["toe_front_y"],
        ],
        dtype=float,
    )
    front_z_scale_mm_per_px = fit_vertical_scale(front_origin_y, front_z_points, front_z_targets)

    side_cd_dx_px = float(side_row0["toe_side_x"] - side_row0[side_c_x_col])
    side_cd_dz_mm = float(SIDE_C_Z_MM - SIDE_D_Z_MM)
    side_cd_dx_mm = float(np.sqrt(max(SIDE_CD_MM**2 - side_cd_dz_mm**2, 0.0)))
    side_x_scale_mm_per_px = safe_horizontal_scale(side_cd_dx_px, side_cd_dx_mm, side_z_scale_mm_per_px)

    front_cd_dx_px = float(front_row0["toe_front_x"] - front_row0[front_c_x_col])
    front_cd_dz_mm = float(FRONT_C_Z_MM - FRONT_D_Z_MM)
    front_cd_dy_mm = float(np.sqrt(max(SIDE_CD_MM**2 - front_cd_dz_mm**2, 0.0)))
    front_y_scale_mm_per_px = safe_horizontal_scale(front_cd_dx_px, front_cd_dy_mm, front_z_scale_mm_per_px)

    fused = pd.DataFrame()
    fused["common_frame_idx"] = np.arange(count, dtype=int)
    fused["front_frame_idx"] = pd.to_numeric(front["frame_idx"], errors="coerce").astype(int)
    fused["side_frame_idx"] = pd.to_numeric(side["frame_idx"], errors="coerce").astype(int)

    # A = hip
    fused["A_X_mm"] = (pd.to_numeric(side["hip_side_x"], errors="coerce") - side_origin_x) * side_x_scale_mm_per_px
    fused["A_Y_mm"] = (front_origin_x - pd.to_numeric(front["hip_front_x"], errors="coerce")) * front_y_scale_mm_per_px
    fused["A_Z_mm"] = (side_origin_y - pd.to_numeric(side["hip_side_y"], errors="coerce")) * side_z_scale_mm_per_px

    # B = knee
    fused["B_X_mm"] = (pd.to_numeric(side["knee_side_x"], errors="coerce") - side_origin_x) * side_x_scale_mm_per_px
    fused["B_Y_mm"] = (front_origin_x - pd.to_numeric(front["knee_front_x"], errors="coerce")) * front_y_scale_mm_per_px
    fused["B_Z_mm"] = (side_origin_y - pd.to_numeric(side["knee_side_y"], errors="coerce")) * side_z_scale_mm_per_px

    # C = front lace / side third marker slot.
    fused["C_X_mm"] = (pd.to_numeric(side[side_c_x_col], errors="coerce") - side_origin_x) * side_x_scale_mm_per_px
    fused["C_Y_mm"] = (front_origin_x - pd.to_numeric(front[front_c_x_col], errors="coerce")) * front_y_scale_mm_per_px
    fused["C_Z_mm"] = (side_origin_y - pd.to_numeric(side[side_c_y_col], errors="coerce")) * side_z_scale_mm_per_px

    # D = toe
    fused["D_X_mm"] = (pd.to_numeric(side["toe_side_x"], errors="coerce") - side_origin_x) * side_x_scale_mm_per_px
    fused["D_Y_mm"] = (front_origin_x - pd.to_numeric(front["toe_front_x"], errors="coerce")) * front_y_scale_mm_per_px
    fused["D_Z_mm"] = (side_origin_y - pd.to_numeric(side["toe_side_y"], errors="coerce")) * side_z_scale_mm_per_px

    # Source visibility and area for downstream filtering.
    for src, dst in [
        ("hip_front_visible", "A_front_visible"),
        ("knee_front_visible", "B_front_visible"),
        ("lace_front_visible", "C_front_visible"),
        ("toe_front_visible", "D_front_visible"),
        ("hip_side_visible", "A_side_visible"),
        ("knee_side_visible", "B_side_visible"),
        ("heel_side_visible", "C_side_visible"),
        ("toe_side_visible", "D_side_visible"),
    ]:
        table = front if src in front.columns else side
        fused[dst] = pd.to_numeric(table[src], errors="coerce").fillna(0).astype(int)

    fused["A_visible"] = np.minimum(fused["A_front_visible"], fused["A_side_visible"])
    fused["B_visible"] = np.minimum(fused["B_front_visible"], fused["B_side_visible"])
    fused["C_visible"] = np.minimum(fused["C_front_visible"], fused["C_side_visible"])
    fused["D_visible"] = np.minimum(fused["D_front_visible"], fused["D_side_visible"])

    # Per-view Z estimates for calibration diagnostics.
    for key, col_y in [("A", "hip_front_y"), ("B", "knee_front_y"), ("C", front_c_y_col), ("D", "toe_front_y")]:
        fused[f"{key}_front_Z_est_mm"] = (front_origin_y - pd.to_numeric(front[col_y], errors="coerce")) * front_z_scale_mm_per_px

    output_csv = output_dir / "approx_3d_right_leg.csv"
    fused.to_csv(output_csv, index=False, encoding="utf-8-sig")

    summary = {
        "subset_dir": str(subset_dir),
        "frame_count_used": int(count),
        "front_origin_json": str(Path(args.front_origin_json)),
        "side_origin_json": str(Path(args.side_origin_json)),
        "axis_convention": {
            "side": {"positive_x": "right", "positive_z": "up"},
            "front": {"positive_y": "left"},
        },
        "source_point_mapping": {
            "A": {"front": "hip_front", "side": "hip_side"},
            "B": {"front": "knee_front", "side": "knee_side"},
            "C": {"front": front_c_x_col.replace("_x", ""), "side": side_c_x_col.replace("_x", "")},
            "D": {"front": "toe_front", "side": "toe_side"},
        },
        "calibration_mm": {
            "side": {"A_Z": SIDE_A_Z_MM, "B_Z": SIDE_B_Z_MM, "C_Z": SIDE_C_Z_MM, "D_Z": SIDE_D_Z_MM, "CD": SIDE_CD_MM, "shoe_length": SIDE_SHOE_LENGTH_MM},
            "front": {"A_Z": FRONT_A_Z_MM, "B_Z": FRONT_B_Z_MM, "C_Z": FRONT_C_Z_MM, "D_Z": FRONT_D_Z_MM},
        },
        "scales_mm_per_px": {
            "side_x": side_x_scale_mm_per_px,
            "side_z": side_z_scale_mm_per_px,
            "front_y": front_y_scale_mm_per_px,
            "front_z_for_check_only": front_z_scale_mm_per_px,
        },
        "reference_row": {
            "front_frame_idx": int(front_row0["frame_idx"]),
            "side_frame_idx": int(side_row0["frame_idx"]),
        },
        "notes": [
            "This version pairs front and side rows by order because frame counts are already matched.",
            "Front contributes Y, side contributes X and Z.",
            "Front Z is still computed for calibration diagnostics but fused Z comes from side.",
            "Current side C source is taken from heel_side because that is the available third side point column in the CSV.",
        ],
    }
    (output_dir / "fusion_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output_csv)
    print(output_dir / "fusion_summary.json")


if __name__ == "__main__":
    main()
