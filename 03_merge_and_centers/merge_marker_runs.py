from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


RUN_PATTERN = re.compile(
    r"^(?P<label>.+)_(?P<view>front|side)_(?P<start>\d{6})_(?P<end>end|\d{6})_(?P<stamp>\d{8}_\d{6})$"
)

VIEW_COLORS = {
    "front": {
        "hip_front": (255, 255, 0),
        "knee_front": (0, 255, 255),
        "lace_front": (255, 128, 0),
        "toe_front": (0, 128, 255),
    },
    "side": {
        "hip_side": (255, 255, 0),
        "knee_side": (0, 255, 255),
        "heel_side": (255, 128, 0),
        "toe_side": (0, 128, 255),
    },
}


@dataclass
class RunInfo:
    path: Path
    name: str
    view: str
    start: int
    end_text: str
    stamp: datetime


def safe_imread_gray(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def safe_imwrite(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or ".png"
    ok, buffer = cv2.imencode(ext, image)
    if not ok:
        raise RuntimeError(f"could not encode image for {path}")
    buffer.tofile(str(path))


def parse_runs(root: Path) -> list[RunInfo]:
    runs: list[RunInfo] = []
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        match = RUN_PATTERN.match(entry.name)
        if not match:
            continue
        runs.append(
            RunInfo(
                path=entry,
                name=entry.name,
                view=match.group("view"),
                start=int(match.group("start")),
                end_text=match.group("end"),
                stamp=datetime.strptime(match.group("stamp"), "%Y%m%d_%H%M%S"),
            )
        )
    runs.sort(key=lambda x: x.stamp)
    return runs


def list_object_keys(run: RunInfo) -> list[str]:
    masks_dir = run.path / "masks"
    keys = sorted([p.name for p in masks_dir.iterdir() if p.is_dir() and p.name != "combined"])
    if not keys:
        raise RuntimeError(f"no mask layers found in {run.path}")
    return keys


def merge_view_runs(
    runs: list[RunInfo],
    output_root: Path,
) -> tuple[Path, dict]:
    if not runs:
        raise RuntimeError("no runs to merge")
    view = runs[0].view
    object_keys = list_object_keys(runs[0])
    for run in runs[1:]:
        keys = list_object_keys(run)
        if keys != object_keys:
            raise RuntimeError(f"mask layer mismatch in {run.path}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    merged_dir = output_root / f"{view}_merged_{stamp}"
    masks_root = merged_dir / "masks"
    for key in object_keys + ["combined"]:
        (masks_root / key).mkdir(parents=True, exist_ok=True)

    source_by_layer: dict[str, dict[int, Path]] = {key: {} for key in object_keys}
    source_run_by_layer: dict[str, dict[int, str]] = {key: {} for key in object_keys}

    for run in runs:
        for key in object_keys:
            layer_dir = run.path / "masks" / key
            for mask_path in sorted(layer_dir.glob("*.png")):
                if not mask_path.stem.isdigit():
                    continue
                frame_idx = int(mask_path.stem)
                source_by_layer[key][frame_idx] = mask_path
                source_run_by_layer[key][frame_idx] = run.name

    all_frames = sorted({idx for layer_map in source_by_layer.values() for idx in layer_map})
    if not all_frames:
        raise RuntimeError(f"no frames found for {view}")

    frame_source_summary: dict[int, dict[str, str]] = {}
    for frame_idx in tqdm(all_frames, desc=f"merge_masks_{view}", unit="frame"):
        combined: np.ndarray | None = None
        per_frame_sources: dict[str, str] = {}
        for key in object_keys:
            src = source_by_layer[key].get(frame_idx)
            if src is None:
                continue
            dst = masks_root / key / f"{frame_idx:06d}.png"
            shutil.copy2(src, dst)
            mask = safe_imread_gray(dst)
            if mask is None:
                continue
            combined = mask.copy() if combined is None else np.maximum(combined, mask)
            per_frame_sources[key] = source_run_by_layer[key][frame_idx]
        if combined is not None:
            safe_imwrite(masks_root / "combined" / f"{frame_idx:06d}.png", combined)
        if per_frame_sources:
            frame_source_summary[frame_idx] = per_frame_sources

    summary = {
        "view": view,
        "source_runs": [
            {
                "name": run.name,
                "timestamp": run.stamp.strftime("%Y-%m-%d %H:%M:%S"),
            }
            for run in runs
        ],
        "object_keys": object_keys,
        "merged_frame_start": all_frames[0],
        "merged_frame_end": all_frames[-1],
        "merged_frame_count": len(all_frames),
    }
    (merged_dir / "merge_info.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (merged_dir / "frame_sources.json").write_text(
        json.dumps({f"{k:06d}": v for k, v in frame_source_summary.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return merged_dir, summary


def render_overlay_video(
    video_path: Path,
    merged_dir: Path,
    view: str,
) -> Path:
    colors = VIEW_COLORS[view]
    masks_root = merged_dir / "masks"
    object_keys = sorted(colors.keys())
    frame_files = sorted((masks_root / "combined").glob("*.png"))
    frame_indices = [int(p.stem) for p in frame_files if p.stem.isdigit()]
    if not frame_indices:
        raise RuntimeError(f"no merged masks in {merged_dir}")
    last_frame = max(frame_indices)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_path = merged_dir / "sam2_marker_overlay_merged.mp4"
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"could not open video writer: {output_path}")

    frame_idx = 0
    try:
        for _ in tqdm(range(last_frame + 1), desc=f"render_overlay_{view}", unit="frame"):
            ok, frame = cap.read()
            if not ok:
                break
            overlay = frame.copy()
            for key in object_keys:
                mask_path = masks_root / key / f"{frame_idx:06d}.png"
                if not mask_path.exists():
                    continue
                mask = safe_imread_gray(mask_path)
                if mask is None:
                    continue
                active = mask > 0
                if np.any(active):
                    overlay[active] = (
                        0.65 * overlay[active] + 0.35 * np.array(colors[key], dtype=np.float32)
                    ).astype(np.uint8)
            cv2.putText(overlay, f"frame {frame_idx}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            writer.write(overlay)
            frame_idx += 1
    finally:
        cap.release()
        writer.release()
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path(r"E:\Alfred\Desktop\新学期动力学任务\跑步机测试\sam2_workflow\tracking_results_sam2_markers"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(r"E:\Alfred\Desktop\新学期动力学任务\跑步机测试\sam2_workflow\tracking_results_sam2_markers_merged"),
    )
    parser.add_argument(
        "--front-video",
        type=Path,
        default=Path(r"E:\Alfred\Desktop\新学期动力学任务\跑步机测试\压缩视频\正面.mp4"),
    )
    parser.add_argument(
        "--side-video",
        type=Path,
        default=Path(r"E:\Alfred\Desktop\新学期动力学任务\跑步机测试\压缩视频\侧面.mp4"),
    )
    args = parser.parse_args()

    runs = parse_runs(args.runs_root)
    args.output_root.mkdir(parents=True, exist_ok=True)

    for view in ("front", "side"):
        view_runs = [run for run in runs if run.view == view]
        if not view_runs:
            continue
        merged_dir, summary = merge_view_runs(view_runs, args.output_root)
        video_path = args.front_video if view == "front" else args.side_video
        overlay_path = render_overlay_video(video_path, merged_dir, view)
        summary["overlay_video"] = str(overlay_path)
        (merged_dir / "merge_info.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(merged_dir)
        print(overlay_path)


if __name__ == "__main__":
    main()
