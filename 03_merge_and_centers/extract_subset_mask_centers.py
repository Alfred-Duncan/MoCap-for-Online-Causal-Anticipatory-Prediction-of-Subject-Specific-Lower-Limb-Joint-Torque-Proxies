from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import cv2
import numpy as np
from tqdm import tqdm


MaskResult = Dict[str, object]


def read_mask(path: Path) -> np.ndarray:
    mask = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"failed to read mask: {path}")
    return mask


def compute_centroid(mask: np.ndarray) -> Tuple[float | None, float | None]:
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        return None, None
    return float(xs.mean()), float(ys.mean())


def trim_front_toe_mask(mask: np.ndarray, reference_area: int) -> np.ndarray:
    coords = np.column_stack(np.nonzero(mask > 0))
    area = len(coords)
    if area == 0 or area <= reference_area:
        return (mask > 0).astype(np.uint8) * 255

    height = mask.shape[0]
    ys = coords[:, 0]
    xs = coords[:, 1]

    # Priority from lower-left toward upper-right.
    # Lower-left pixels have smaller x and larger y.
    scores = xs.astype(np.int64) + (height - 1 - ys).astype(np.int64)
    order = np.lexsort((ys, xs, scores))
    keep = coords[order[:reference_area]]

    trimmed = np.zeros_like(mask, dtype=np.uint8)
    trimmed[keep[:, 0], keep[:, 1]] = 255
    return trimmed


def collect_layer_files(layer_dir: Path) -> Dict[int, Path]:
    files: Dict[int, Path] = {}
    for path in layer_dir.glob("*.png"):
        try:
            frame_idx = int(path.stem)
        except ValueError:
            continue
        files[frame_idx] = path
    return files


def process_one_mask(
    view: str,
    layer: str,
    frame_idx: int,
    path: Path,
    toe_reference_area: int | None,
) -> MaskResult:
    raw_mask = read_mask(path)
    raw_area = int((raw_mask > 0).sum())

    used_mask = raw_mask
    used_area = raw_area
    if view == "front" and layer == "toe_front" and toe_reference_area is not None:
        used_mask = trim_front_toe_mask(raw_mask, toe_reference_area)
        used_area = int((used_mask > 0).sum())

    x, y = compute_centroid(used_mask)
    result: MaskResult = {
        "view": view,
        "layer": layer,
        "frame_idx": frame_idx,
        "x": x,
        "y": y,
        "area": used_area,
        "visible": 1 if used_area > 0 else 0,
    }

    if view == "front" and layer == "toe_front":
        result["raw_area"] = raw_area
        result["used_area"] = used_area

    return result


def write_view_csv(
    output_path: Path,
    frame_indices: List[int],
    layers: List[str],
    results_by_layer: Dict[str, Dict[int, MaskResult]],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["frame_idx"]
    for layer in layers:
        fieldnames.extend(
            [
                f"{layer}_x",
                f"{layer}_y",
                f"{layer}_area",
                f"{layer}_visible",
            ]
        )
        if layer == "toe_front":
            fieldnames.extend(
                [
                    "toe_front_raw_area",
                    "toe_front_used_area",
                ]
            )

    with output_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for frame_idx in frame_indices:
            row: Dict[str, object] = {"frame_idx": frame_idx}
            for layer in layers:
                result = results_by_layer.get(layer, {}).get(frame_idx)
                row[f"{layer}_x"] = "" if result is None or result["x"] is None else f"{float(result['x']):.6f}"
                row[f"{layer}_y"] = "" if result is None or result["y"] is None else f"{float(result['y']):.6f}"
                row[f"{layer}_area"] = 0 if result is None else int(result["area"])
                row[f"{layer}_visible"] = 0 if result is None else int(result["visible"])
                if layer == "toe_front":
                    row["toe_front_raw_area"] = 0 if result is None else int(result.get("raw_area", 0))
                    row["toe_front_used_area"] = 0 if result is None else int(result.get("used_area", 0))
            writer.writerow(row)


def process_view(
    subset_dir: Path,
    view: str,
    workers: int,
) -> Dict[str, object]:
    view_dir = subset_dir / view
    masks_dir = view_dir / "masks"
    if not masks_dir.exists():
        raise FileNotFoundError(f"masks dir not found: {masks_dir}")

    layers = sorted([p.name for p in masks_dir.iterdir() if p.is_dir()])
    layer_files: Dict[str, Dict[int, Path]] = {layer: collect_layer_files(masks_dir / layer) for layer in layers}

    toe_reference_area: int | None = None
    if view == "front" and "toe_front" in layer_files and layer_files["toe_front"]:
        first_toe_frame = min(layer_files["toe_front"].keys())
        first_toe_path = layer_files["toe_front"][first_toe_frame]
        toe_reference_area = int((read_mask(first_toe_path) > 0).sum())

    tasks: List[Tuple[str, str, int, Path, int | None]] = []
    all_frame_indices = set()
    for layer, files in layer_files.items():
        for frame_idx, path in files.items():
            tasks.append((view, layer, frame_idx, path, toe_reference_area))
            all_frame_indices.add(frame_idx)

    results_by_layer: Dict[str, Dict[int, MaskResult]] = {layer: {} for layer in layers}
    desc = f"{view} masks"

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for result in tqdm(executor.map(lambda args: process_one_mask(*args), tasks), total=len(tasks), desc=desc):
            layer = str(result["layer"])
            frame_idx = int(result["frame_idx"])
            results_by_layer[layer][frame_idx] = result

    frame_indices = sorted(all_frame_indices)
    output_csv = subset_dir / f"{view}_mask_centers.csv"
    write_view_csv(output_csv, frame_indices, layers, results_by_layer)

    summary = {
        "view": view,
        "layers": layers,
        "frame_count": len(frame_indices),
        "task_count": len(tasks),
        "output_csv": str(output_csv),
    }
    if view == "front":
        summary["toe_front_reference_area"] = toe_reference_area

    summary_path = subset_dir / f"{view}_mask_centers_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract mask centroids from paired SAM2 marker subset. Front toe uses reference-area trimming."
    )
    parser.add_argument(
        "--subset-dir",
        type=Path,
        default=Path(
            r"E:\Alfred\Desktop\新学期动力学任务\跑步机测试\sam2_workflow\tracking_results_sam2_markers_merged\paired_subset_20260504_135636"
        ),
        help="paired subset directory containing front/side folders",
    )
    parser.add_argument("--workers", type=int, default=12, help="thread count")
    args = parser.parse_args()

    subset_dir = args.subset_dir
    if not subset_dir.exists():
        raise FileNotFoundError(f"subset dir not found: {subset_dir}")

    started = time.time()
    summaries = {
        "subset_dir": str(subset_dir),
        "workers": args.workers,
        "views": [],
    }

    for view in ("front", "side"):
        summaries["views"].append(process_view(subset_dir, view, args.workers))

    summaries["elapsed_sec"] = round(time.time() - started, 3)
    (subset_dir / "mask_centers_summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"saved center CSVs to: {subset_dir}")


if __name__ == "__main__":
    main()
