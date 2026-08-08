from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from tqdm import tqdm


@dataclass
class CopyJob:
    name: str
    src_dir: Path
    dst_dir: Path
    start_frame: int
    end_frame: int


def collect_copy_tasks(src_masks: Path, dst_masks: Path, start_frame: int, end_frame: int) -> tuple[list[tuple[Path, Path]], list[str]]:
    layers = sorted([p.name for p in src_masks.iterdir() if p.is_dir()])
    tasks: list[tuple[Path, Path]] = []
    for layer in layers:
        src_layer = src_masks / layer
        dst_layer = dst_masks / layer
        dst_layer.mkdir(parents=True, exist_ok=True)
        for frame_idx in range(start_frame, end_frame + 1):
            fname = f"{frame_idx:06d}.png"
            src_file = src_layer / fname
            if src_file.exists():
                tasks.append((src_file, dst_layer / fname))
    return tasks, layers


def copy_one(task: tuple[Path, Path]) -> None:
    src, dst = task
    if not dst.parent.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def run_job(job: CopyJob, workers: int) -> dict:
    src_masks = job.src_dir / "masks"
    dst_masks = job.dst_dir / "masks"
    dst_masks.mkdir(parents=True, exist_ok=True)

    tasks, layers = collect_copy_tasks(src_masks, dst_masks, job.start_frame, job.end_frame)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(tqdm(executor.map(copy_one, tasks), total=len(tasks), desc=job.name, unit="file"))

    summary = {
        "view": job.name,
        "source_dir": str(job.src_dir),
        "start_frame": job.start_frame,
        "end_frame": job.end_frame,
        "frame_count": job.end_frame - job.start_frame + 1,
        "layers": layers,
        "copied_file_count": len(tasks),
    }
    (job.dst_dir / "subset_info.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--merged-root",
        type=Path,
        default=Path(r"E:\Alfred\Desktop\新学期动力学任务\跑步机测试\sam2_workflow\tracking_results_sam2_markers_merged"),
    )
    parser.add_argument("--front-src", default="front_merged_20260504_133026")
    parser.add_argument("--side-src", default="side_merged_20260504_133026")
    parser.add_argument("--front-start", type=int, default=0)
    parser.add_argument("--front-end", type=int, default=18881)
    parser.add_argument("--side-start", type=int, default=1200)
    parser.add_argument("--side-end", type=int, default=20081)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = args.merged_root / f"paired_subset_{stamp}"
    out_root.mkdir(parents=True, exist_ok=True)

    jobs = [
        CopyJob(
            name="front",
            src_dir=args.merged_root / args.front_src,
            dst_dir=out_root / "front",
            start_frame=args.front_start,
            end_frame=args.front_end,
        ),
        CopyJob(
            name="side",
            src_dir=args.merged_root / args.side_src,
            dst_dir=out_root / "side",
            start_frame=args.side_start,
            end_frame=args.side_end,
        ),
    ]

    results = {}
    for job in jobs:
        if not job.src_dir.exists():
            raise FileNotFoundError(job.src_dir)
        results[job.name] = run_job(job, args.workers)

    (out_root / "subset_summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out_root)


if __name__ == "__main__":
    main()
