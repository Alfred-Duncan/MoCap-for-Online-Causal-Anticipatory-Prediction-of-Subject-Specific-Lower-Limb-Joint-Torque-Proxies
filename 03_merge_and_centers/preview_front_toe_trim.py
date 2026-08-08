from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


def read_mask(path: Path) -> np.ndarray:
    mask = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"failed to read mask: {path}")
    return mask


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or ".png"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        raise RuntimeError(f"failed to encode image: {path}")
    path.write_bytes(encoded.tobytes())


def compute_centroid(mask: np.ndarray) -> Tuple[float, float] | None:
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def trim_to_reference_area(mask: np.ndarray, ref_area: int) -> np.ndarray:
    coords = np.column_stack(np.nonzero(mask > 0))
    area = len(coords)
    if area == 0 or area <= ref_area:
        return (mask > 0).astype(np.uint8) * 255

    h, _w = mask.shape
    ys = coords[:, 0]
    xs = coords[:, 1]
    # Priority from lower-left toward upper-right.
    # Smaller score means closer to bottom-left in image coordinates.
    scores = xs.astype(np.int64) + (h - 1 - ys).astype(np.int64)
    order = np.lexsort((ys, xs, scores))
    keep = coords[order[:ref_area]]

    trimmed = np.zeros_like(mask, dtype=np.uint8)
    trimmed[keep[:, 0], keep[:, 1]] = 255
    return trimmed


def draw_overlay(frame: np.ndarray, raw_mask: np.ndarray, trimmed_mask: np.ndarray, raw_center, trimmed_center) -> np.ndarray:
    overlay = frame.copy()

    raw_color = np.zeros_like(frame)
    raw_color[:, :, 2] = 255
    trimmed_color = np.zeros_like(frame)
    trimmed_color[:, :, 1] = 255

    raw_bool = raw_mask > 0
    trimmed_bool = trimmed_mask > 0
    overlay[raw_bool] = cv2.addWeighted(overlay, 0.55, raw_color, 0.45, 0)[raw_bool]
    overlay[trimmed_bool] = cv2.addWeighted(overlay, 0.30, trimmed_color, 0.70, 0)[trimmed_bool]

    raw_contours, _ = cv2.findContours((raw_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    trimmed_contours, _ = cv2.findContours((trimmed_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, raw_contours, -1, (0, 0, 255), 2)
    cv2.drawContours(overlay, trimmed_contours, -1, (0, 255, 0), 2)

    if raw_center is not None:
        cv2.circle(overlay, (round(raw_center[0]), round(raw_center[1])), 5, (0, 0, 255), -1)
    if trimmed_center is not None:
        cv2.circle(overlay, (round(trimmed_center[0]), round(trimmed_center[1])), 5, (0, 255, 255), -1)

    text_lines = [
        "red=raw toe mask",
        "green=trimmed toe mask",
        f"raw area={int((raw_mask > 0).sum())}",
        f"trimmed area={int((trimmed_mask > 0).sum())}",
    ]
    y = 34
    for line in text_lines:
        cv2.putText(overlay, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(overlay, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 1, cv2.LINE_AA)
        y += 34
    return overlay


def read_video_frame(video_path: Path, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {video_path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"failed to read frame {frame_idx} from {video_path}")
        return frame
    finally:
        cap.release()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset-dir", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frames", type=int, nargs="*", default=[0, 12000])
    args = parser.parse_args()

    toe_dir = args.subset_dir / "front" / "masks" / "toe_front"
    if not toe_dir.exists():
        raise FileNotFoundError(f"toe_front dir not found: {toe_dir}")

    toe_files = sorted(toe_dir.glob("*.png"))
    if not toe_files:
        raise RuntimeError(f"no toe masks found in {toe_dir}")

    first_file = toe_files[0]
    last_file = toe_files[-1]
    first_idx = int(first_file.stem)
    last_idx = int(last_file.stem)

    frame_indices: List[int] = []
    frame_indices.extend(args.frames)
    if last_idx not in frame_indices:
        frame_indices.append(last_idx)
    frame_indices = sorted(dict.fromkeys(frame_indices))

    ref_mask = read_mask(first_file)
    ref_area = int((ref_mask > 0).sum())

    summary_lines = [
        f"reference_file={first_file.name}",
        f"reference_area={ref_area}",
        f"actual_last_frame={last_idx}",
        "",
    ]

    for frame_idx in frame_indices:
        mask_path = toe_dir / f"{frame_idx:06d}.png"
        if not mask_path.exists():
            summary_lines.append(f"frame={frame_idx}: missing mask")
            continue

        raw_mask = read_mask(mask_path)
        trimmed_mask = trim_to_reference_area(raw_mask, ref_area)
        raw_center = compute_centroid(raw_mask)
        trimmed_center = compute_centroid(trimmed_mask)
        frame = read_video_frame(args.video, frame_idx)
        overlay = draw_overlay(frame, raw_mask, trimmed_mask, raw_center, trimmed_center)

        base = args.output_dir / f"frame_{frame_idx:06d}"
        save_image(base.with_name(base.name + "_video_frame.png"), frame)
        save_image(base.with_name(base.name + "_raw_mask.png"), raw_mask)
        save_image(base.with_name(base.name + "_trimmed_mask.png"), trimmed_mask)
        save_image(base.with_name(base.name + "_overlay.png"), overlay)

        summary_lines.append(
            f"frame={frame_idx}: raw_area={(raw_mask > 0).sum()} trimmed_area={(trimmed_mask > 0).sum()} raw_center={raw_center} trimmed_center={trimmed_center}"
        )

    (args.output_dir / "summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")
    print(f"saved preview to: {args.output_dir}")


if __name__ == "__main__":
    main()
