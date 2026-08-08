from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import plot_pcm_signals as emg_tools


DEFAULT_DIR = emg_tools.DEFAULT_DIR / "cleaned_pcm_export"


def build_axis(n_samples: int, fs: float | None) -> tuple[np.ndarray, str]:
    if fs and fs > 0:
        return np.arange(n_samples, dtype=np.float64) / fs, "Time (s)"
    return np.arange(n_samples, dtype=np.float64), "Sample Index"


def preview_pcm(directory: Path, fs: float | None, show: bool) -> Path:
    pcm_files = sorted(directory.glob("*.pcm"))
    if not pcm_files:
        raise FileNotFoundError(f"No .pcm files found in: {directory}")

    rows = len(pcm_files)
    fig, axes = plt.subplots(rows, 1, figsize=(16, max(4 * rows, 8)), constrained_layout=True)
    axes = np.atleast_1d(axes)

    for ax, file_path in zip(axes, pcm_files):
        dtype = emg_tools.detect_dtype(file_path)
        data = np.fromfile(file_path, dtype=dtype).astype(np.float64)
        x, x_label = build_axis(len(data), fs)

        ax.plot(x, data, linewidth=0.9, color="#1f77b4")
        ax.set_title(f"{file_path.stem} | dtype={dtype}")
        ax.set_xlabel(x_label)
        ax.set_ylabel("Amplitude")
        ax.grid(alpha=0.25)

        summary = (
            f"N={len(data):,}\n"
            f"min={np.nanmin(data):.5f}\n"
            f"max={np.nanmax(data):.5f}\n"
            f"mean={np.nanmean(data):.5f}\n"
            f"std={np.nanstd(data):.5f}"
        )
        ax.text(
            0.01,
            0.98,
            summary,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.78, "edgecolor": "#BBBBBB"},
        )

    output_path = directory / "preview_exported_pcm.png"
    fig.suptitle("Preview of Exported Cleaned PCM Signals", fontsize=16)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")

    print(f"Saved preview figure: {output_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preview exported cleaned PCM files without additional processing.")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="Directory containing exported .pcm files.")
    parser.add_argument("--fs", type=float, default=None, help="Optional sampling rate for the x-axis.")
    parser.add_argument("--no-show", action="store_true", help="Save figure without opening a window.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    preview_pcm(directory=args.dir, fs=args.fs, show=not args.no_show)


if __name__ == "__main__":
    main()
