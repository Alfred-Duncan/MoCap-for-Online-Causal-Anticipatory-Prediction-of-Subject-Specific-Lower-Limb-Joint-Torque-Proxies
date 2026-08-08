from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import plot_pcm_signals as emg_tools


DEFAULT_DIR = emg_tools.DEFAULT_DIR


def finalize_for_export(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).copy()
    finite = np.isfinite(values)
    if finite.sum() == len(values):
        return values
    if finite.sum() < 2:
        fill = float(np.nanmedian(values)) if np.isfinite(np.nanmedian(values)) else 0.0
        values[~finite] = fill
        return values
    idx = np.arange(len(values))
    values[~finite] = np.interp(idx[~finite], idx[finite], values[finite])
    return values


def export_signals(
    directory: Path,
    output_subdir: str,
    series_name: str,
    threshold: float,
    low_threshold: float,
    high_global_sigma: float,
    high_local_sigma: float,
) -> Path:
    pcm_files = sorted(directory.glob("*.pcm"))
    if not pcm_files:
        raise FileNotFoundError(f"No .pcm files found in: {directory}")

    out_dir = directory / output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    for file_path in pcm_files:
        dtype = emg_tools.detect_dtype(file_path)
        raw = np.fromfile(file_path, dtype=dtype).astype(np.float64)
        processed = emg_tools.process_signal_array(
            raw,
            threshold=threshold,
            low_threshold=low_threshold,
            high_global_sigma=high_global_sigma,
            high_local_sigma=high_local_sigma,
        )
        if series_name not in processed:
            raise KeyError(f"Unknown series to export: {series_name}")

        export_values = finalize_for_export(processed[series_name]).astype(dtype, copy=False)
        output_path = out_dir / file_path.name
        export_values.tofile(output_path)
        print(f"Saved {series_name} PCM: {output_path}")

    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export cleaned EMG signals back to PCM files.")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="Directory containing source .pcm files.")
    parser.add_argument(
        "--output-subdir",
        type=str,
        default="cleaned_pcm_export",
        help="Subdirectory created under --dir for exported files.",
    )
    parser.add_argument(
        "--series",
        type=str,
        default="cleaned",
        choices=("cleaned", "median_smoothed", "trend"),
        help="Which processed signal to write back.",
    )
    parser.add_argument("--threshold", type=float, default=12.0)
    parser.add_argument("--low-threshold", type=float, default=1e-3)
    parser.add_argument("--high-global-sigma", type=float, default=8.0)
    parser.add_argument("--high-local-sigma", type=float, default=12.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = export_signals(
        directory=args.dir,
        output_subdir=args.output_subdir,
        series_name=args.series,
        threshold=args.threshold,
        low_threshold=args.low_threshold,
        high_global_sigma=args.high_global_sigma,
        high_local_sigma=args.high_local_sigma,
    )
    print(f"Done. Export directory: {out_dir}")


if __name__ == "__main__":
    main()
