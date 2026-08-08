from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm


def compute_limits(df: pd.DataFrame, pad: float = 30.0) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    def axis_limits(cols: list[str]) -> tuple[float, float]:
        values = df[cols].to_numpy(dtype=float).ravel()
        values = values[np.isfinite(values)]
        if values.size == 0:
            return -1.0, 1.0
        return float(values.min()) - pad, float(values.max()) + pad

    return (
        axis_limits(["A_X_mm", "B_X_mm", "C_X_mm", "D_X_mm"]),
        axis_limits(["A_Y_mm", "B_Y_mm", "C_Y_mm", "D_Y_mm"]),
        axis_limits(["A_Z_mm", "B_Z_mm", "C_Z_mm", "D_Z_mm"]),
    )


def apply_axes(ax, xlim, ylim, zlim) -> None:
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_zlim(*zlim)
    ax.set_box_aspect((max(1.0, xlim[1] - xlim[0]), max(1.0, ylim[1] - ylim[0]), max(1.0, zlim[1] - zlim[0])))


def save_static_plot(df: pd.DataFrame, output_path: Path, axis_limits) -> None:
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    xlim, ylim, zlim = axis_limits
    apply_axes(ax, xlim, ylim, zlim)

    for key, color in [("A", "#1f77b4"), ("B", "#ff7f0e"), ("C", "#d62728"), ("D", "#2ca02c")]:
        ax.plot(df[f"{key}_X_mm"], df[f"{key}_Y_mm"], df[f"{key}_Z_mm"], color=color, linewidth=1.6, label=key)

    ax.set_xlabel("X (side right +)")
    ax.set_ylabel("Y (front left +)")
    ax.set_zlabel("Z (up +)")
    ax.set_title("Right Leg 3D Trajectory")
    ax.legend(loc="upper right")
    ax.view_init(elev=18, azim=-58)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def render_frame_png(task) -> None:
    frame_idx, row, trail_rows, axis_limits, trail, output_path = task
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    xlim, ylim, zlim = axis_limits
    apply_axes(ax, xlim, ylim, zlim)

    ax.set_xlabel("X (side right +)")
    ax.set_ylabel("Y (front left +)")
    ax.set_zlabel("Z (up +)")
    ax.set_title("Right Leg 3D Rod Preview")
    ax.view_init(elev=18, azim=-58)

    colors = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#d62728", "D": "#2ca02c", "rod": "#111111"}
    keys = ["A", "B", "C", "D"]
    xs = [float(row[f"{key}_X_mm"]) for key in keys]
    ys = [float(row[f"{key}_Y_mm"]) for key in keys]
    zs = [float(row[f"{key}_Z_mm"]) for key in keys]
    ax.plot(xs, ys, zs, "-", color=colors["rod"], linewidth=3.2)
    for key in keys:
        ax.plot([row[f"{key}_X_mm"]], [row[f"{key}_Y_mm"]], [row[f"{key}_Z_mm"]], "o", color=colors[key], markersize=6)

    trail_df = pd.DataFrame(trail_rows[-trail:])
    for key in keys:
        ax.plot(trail_df[f"{key}_X_mm"], trail_df[f"{key}_Y_mm"], trail_df[f"{key}_Z_mm"], "-", color=colors[key], alpha=0.35, linewidth=1.2)

    ax.text2D(0.03, 0.95, f"frame={int(row['common_frame_idx'])}", transform=ax.transAxes)
    plt.tight_layout()
    fig.savefig(output_path, dpi=110)
    plt.close(fig)


def save_animation_mp4_parallel(df: pd.DataFrame, output_path: Path, fps: float, trail: int, axis_limits, workers: int) -> None:
    frames_dir = output_path.parent / f"{output_path.stem}_frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)

    records = df.to_dict(orient="records")
    tasks = []
    for idx, row in enumerate(records):
        start = max(0, idx - trail + 1)
        trail_rows = records[start : idx + 1]
        frame_path = frames_dir / f"frame_{idx:06d}.png"
        tasks.append((idx, row, trail_rows, axis_limits, trail, frame_path))

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(render_frame_png, task) for task in tasks]
        for _ in tqdm(as_completed(futures), total=len(futures), desc="Rendering 3D frames"):
            pass

    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(frames_dir / "frame_%06d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)


def create_sped_up_copy(src: Path, dst: Path, speed: float) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-an",
        "-filter:v",
        f"setpts=PTS/{speed}",
        str(dst),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create rod-only 3D preview for treadmill right-leg fusion.")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=0, help="0 means all rows")
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--trail", type=int, default=24)
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    parser.add_argument("--speed-multiplier", type=float, default=3.0)
    parser.add_argument("--generate-speedup", action="store_true", help="also write an additional sped-up copy")
    parser.add_argument("--output-dir", default="")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    output_dir = Path(args.output_dir) if args.output_dir else csv_path.parent / "preview_3d_right_leg"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    end = len(df) if args.count <= 0 else min(len(df), args.start + args.count)
    subset = df.iloc[args.start:end].reset_index(drop=True)
    axis_limits = compute_limits(df)

    static_path = output_dir / f"trajectory_{args.start:05d}_{end - 1:05d}.png"
    video_path = output_dir / f"preview_{args.start:05d}_{end - 1:05d}.mp4"
    fast_video_path = output_dir / f"preview_{args.start:05d}_{end - 1:05d}_x3.mp4"

    save_static_plot(subset, static_path, axis_limits)
    save_animation_mp4_parallel(subset, video_path, fps=args.fps, trail=args.trail, axis_limits=axis_limits, workers=args.workers)
    if args.generate_speedup:
        create_sped_up_copy(video_path, fast_video_path, args.speed_multiplier)

    print(static_path)
    print(video_path)
    if args.generate_speedup:
        print(fast_video_path)


if __name__ == "__main__":
    main()
