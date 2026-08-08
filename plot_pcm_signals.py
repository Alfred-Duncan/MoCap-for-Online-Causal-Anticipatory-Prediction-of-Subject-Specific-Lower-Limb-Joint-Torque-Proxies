from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator, NullFormatter


DEFAULT_DIR = Path(
    "E:/Alfred/Desktop/"
    "\u65b0\u5b66\u671f\u52a8\u529b\u5b66\u4efb\u52a1/"
    "\u8dd1\u6b65\u673a\u6d4b\u8bd5/"
    "\u7535\u4fe1\u53f7"
)


def detect_dtype(file_path: Path) -> np.dtype:
    size = file_path.stat().st_size
    if size % np.dtype(np.float64).itemsize == 0:
        probe = np.fromfile(
            file_path,
            dtype=np.float64,
            count=min(20_000, size // np.dtype(np.float64).itemsize),
        )
        if probe.size:
            finite_probe = probe[np.isfinite(probe)]
            if finite_probe.size:
                abs_median = float(np.median(np.abs(finite_probe)))
                if 0 < abs_median < 1:
                    return np.dtype(np.float64)

    for dtype in (np.float32, np.int16):
        if size % np.dtype(dtype).itemsize == 0:
            return np.dtype(dtype)

    raise ValueError(f"Cannot infer data type for file: {file_path}")


def moving_average(data: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or data.size < window:
        return data.copy()
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(data, kernel, mode="same")


def moving_average_ignore_nan(data: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or data.size < window:
        return data.copy()
    kernel = np.ones(window, dtype=np.float64)
    values = np.nan_to_num(data, nan=0.0)
    weights = np.isfinite(data).astype(np.float64)
    summed = np.convolve(values, kernel, mode="same")
    weight_sum = np.convolve(weights, kernel, mode="same")
    result = np.full_like(values, np.nan, dtype=np.float64)
    valid = weight_sum > 0
    result[valid] = summed[valid] / weight_sum[valid]
    return result


def running_median(data: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or data.size < window:
        return data.copy()
    if window % 2 == 0:
        window += 1
    pad = window // 2
    padded = np.pad(data, (pad, pad), mode="constant", constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, window)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmedian(windows, axis=-1)


def robust_sigma(values: np.ndarray) -> float:
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return 0.0
    median = float(np.median(finite_values))
    mad = float(np.median(np.abs(finite_values - median)))
    if mad > 0:
        return 1.4826 * mad
    std = float(np.std(finite_values))
    return std


def interpolate_masked(data: np.ndarray, mask: np.ndarray, max_gap: int | None = None) -> np.ndarray:
    result = data.astype(np.float64, copy=True)
    if not np.any(mask):
        return result

    valid = ~mask & np.isfinite(data)
    if valid.sum() < 2:
        fill_value = float(np.nanmedian(data)) if np.isfinite(np.nanmedian(data)) else np.nan
        result[mask] = fill_value
        return result

    indices = np.arange(data.size)
    interpolated = np.interp(indices[mask], indices[valid], data[valid])
    result[mask] = interpolated

    if max_gap is not None and max_gap >= 0:
        start = None
        for idx, flagged in enumerate(mask):
            if flagged and start is None:
                start = idx
            elif (not flagged) and start is not None:
                if idx - start > max_gap:
                    result[start:idx] = np.nan
                start = None
        if start is not None and len(mask) - start > max_gap:
            result[start:] = np.nan

    return result


def detect_low_signal(data: np.ndarray, low_threshold: float) -> np.ndarray:
    return np.abs(data) <= low_threshold


def detect_outliers(
    data: np.ndarray,
    threshold: float,
    isolation_ratio: float = 2.0,
    passes: int = 2,
) -> np.ndarray:
    mask = np.zeros_like(data, dtype=bool)
    working = data.copy()

    for _ in range(passes):
        if working.size < 3:
            break

        local_prediction = (working[:-2] + working[2:]) / 2.0
        local_error = np.abs(working[1:-1] - local_prediction)
        local_span = np.abs(working[2:] - working[:-2])
        sigma = robust_sigma(local_error)
        if sigma == 0:
            break

        core_mask = (local_error > threshold * sigma) & (local_error > isolation_ratio * local_span)
        pass_mask = np.zeros_like(working, dtype=bool)
        pass_mask[1:-1] = core_mask
        pass_mask &= ~mask

        if not np.any(pass_mask):
            break

        mask |= pass_mask
        working = interpolate_masked(working, pass_mask)

    return mask


def detect_high_segments(
    data: np.ndarray,
    global_sigma_threshold: float = 8.0,
    local_sigma_threshold: float = 12.0,
    baseline_window: int | None = None,
    max_segment_length: int = 300,
) -> np.ndarray:
    if data.size == 0:
        return np.zeros_like(data, dtype=bool)

    median = float(np.median(data))
    global_sigma = robust_sigma(data)
    if global_sigma == 0:
        return np.zeros_like(data, dtype=bool)

    if baseline_window is None:
        baseline_window = max(801, data.size // 300)
    if baseline_window % 2 == 0:
        baseline_window += 1

    baseline = moving_average(data, baseline_window)
    positive_residual = data - baseline
    residual_sigma = robust_sigma(positive_residual[positive_residual > 0])
    if residual_sigma == 0:
        return np.zeros_like(data, dtype=bool)

    candidate = (
        (data > median + global_sigma_threshold * global_sigma)
        & (positive_residual > local_sigma_threshold * residual_sigma)
    )

    mask = np.zeros_like(candidate, dtype=bool)
    start = None
    for idx, flagged in enumerate(candidate):
        if flagged and start is None:
            start = idx
        elif (not flagged) and start is not None:
            if idx - start <= max_segment_length:
                mask[start:idx] = True
            start = None
    if start is not None and len(candidate) - start <= max_segment_length:
        mask[start:] = True

    return mask


def detect_high_plateaus(
    data: np.ndarray,
    baseline_window: int = 2001,
    sigma_threshold: float = 6.0,
    min_absolute_delta: float = 1e-3,
    max_segment_length: int = 1000,
) -> np.ndarray:
    if data.size == 0:
        return np.zeros_like(data, dtype=bool)
    if baseline_window % 2 == 0:
        baseline_window += 1

    baseline = running_median(data, baseline_window)
    residual = data - baseline
    finite = np.isfinite(residual)
    sigma = robust_sigma(residual[finite])
    if sigma == 0:
        return np.zeros_like(data, dtype=bool)

    candidate = finite & (residual > sigma_threshold * sigma) & (residual > min_absolute_delta)
    mask = np.zeros_like(candidate, dtype=bool)
    start = None
    for idx, flagged in enumerate(candidate):
        if flagged and start is None:
            start = idx
        elif (not flagged) and start is not None:
            if idx - start <= max_segment_length:
                mask[start:idx] = True
            start = None
    if start is not None and len(candidate) - start <= max_segment_length:
        mask[start:] = True

    return mask


def detect_residual_spikes(
    data: np.ndarray,
    median_window: int = 31,
    sigma_threshold: float = 6.0,
    min_absolute_delta: float = 5e-4,
) -> np.ndarray:
    if data.size < 3:
        return np.zeros_like(data, dtype=bool)

    local_median = running_median(data, median_window)
    abs_residual = np.abs(data - local_median)
    local_mad = running_median(abs_residual, median_window)
    local_sigma = 1.4826 * local_mad
    local_sigma = np.maximum(local_sigma, np.median(local_sigma[local_sigma > 0]) if np.any(local_sigma > 0) else 0.0)

    mask = (abs_residual > sigma_threshold * local_sigma) & (abs_residual > min_absolute_delta)

    expanded = mask.copy()
    expanded[1:] |= mask[:-1]
    expanded[:-1] |= mask[1:]
    return expanded


def robust_smooth(data: np.ndarray, median_window: int, mean_window: int) -> tuple[np.ndarray, np.ndarray]:
    median_smoothed = running_median(data, median_window)
    trend = moving_average_ignore_nan(median_smoothed, mean_window)
    return median_smoothed, trend


def expand_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or not np.any(mask):
        return mask.copy()
    expanded = mask.copy()
    for shift in range(1, radius + 1):
        expanded[shift:] |= mask[:-shift]
        expanded[:-shift] |= mask[shift:]
    return expanded


def process_signal_array(
    raw: np.ndarray,
    threshold: float = 12.0,
    low_threshold: float = 1e-3,
    high_global_sigma: float = 8.0,
    high_local_sigma: float = 12.0,
    expand_radius: int = 3,
    max_gap: int = 24,
) -> dict[str, np.ndarray]:
    raw = np.asarray(raw, dtype=np.float64)
    low_mask = detect_low_signal(raw, low_threshold=low_threshold)
    without_low = interpolate_masked(raw, low_mask)
    spike_mask = detect_outliers(without_low, threshold=threshold)
    without_low_and_spike = interpolate_masked(without_low, spike_mask)
    high_mask = detect_high_segments(
        without_low_and_spike,
        global_sigma_threshold=high_global_sigma,
        local_sigma_threshold=high_local_sigma,
    )
    without_primary_bad = interpolate_masked(without_low_and_spike, high_mask)
    plateau_mask = detect_high_plateaus(without_primary_bad)
    without_primary_bad = interpolate_masked(without_primary_bad, plateau_mask)
    residual_mask = detect_residual_spikes(without_primary_bad)
    combined_mask = expand_mask(low_mask | spike_mask | high_mask | plateau_mask | residual_mask, radius=expand_radius)
    cleaned = interpolate_masked(raw, combined_mask, max_gap=max_gap)
    median_window = max(31, raw.size // 10_000)
    if median_window % 2 == 0:
        median_window += 1
    smooth_window = max(201, raw.size // 600)
    if smooth_window % 2 == 0:
        smooth_window += 1
    median_smoothed, trend = robust_smooth(cleaned, median_window=median_window, mean_window=smooth_window)
    return {
        "raw": raw,
        "cleaned": cleaned,
        "median_smoothed": median_smoothed,
        "trend": trend,
        "low_mask": low_mask,
        "spike_mask": spike_mask,
        "high_mask": high_mask,
        "plateau_mask": plateau_mask,
        "residual_mask": residual_mask,
        "mask": combined_mask,
    }


def build_axis(n_samples: int, fs: float | None) -> tuple[np.ndarray, str]:
    if fs and fs > 0:
        return np.arange(n_samples) / fs, "Time (s)"
    return np.arange(n_samples), "Sample Index"


def add_frame_axis(ax: plt.Axes, fs: float | None, video_fps: float | None) -> None:
    if not fs or fs <= 0 or not video_fps or video_fps <= 0:
        return

    def seconds_to_frames(seconds: np.ndarray | float) -> np.ndarray | float:
        return np.asarray(seconds) * video_fps

    def frames_to_seconds(frames: np.ndarray | float) -> np.ndarray | float:
        return np.asarray(frames) / video_fps

    secax = ax.secondary_xaxis("top", functions=(seconds_to_frames, frames_to_seconds))
    secax.set_xlabel(f"Frame @ {video_fps:g} fps")
    secax.xaxis.set_minor_locator(MultipleLocator(1000))
    secax.xaxis.set_minor_formatter(NullFormatter())
    secax.tick_params(axis="x", which="minor", length=4, width=0.8)
    secax.tick_params(axis="x", which="major", length=6, width=1.0)


def add_time_ruler_ticks(ax: plt.Axes, fs: float | None) -> None:
    if not fs or fs <= 0:
        return
    ax.xaxis.set_minor_locator(MultipleLocator(10))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", length=4, width=0.8)
    ax.tick_params(axis="x", which="major", length=6, width=1.0)


def summarize(data: np.ndarray) -> str:
    return (
        f"N={len(data):,}\n"
        f"min={data.min():.5f}\n"
        f"max={data.max():.5f}\n"
        f"mean={data.mean():.5f}\n"
        f"std={data.std():.5f}"
    )


def plot_overview(
    directory: Path,
    fs: float | None,
    video_fps: float | None,
    show: bool,
    threshold: float,
    low_threshold: float,
    high_global_sigma: float,
    high_local_sigma: float,
) -> None:
    pcm_files = sorted(directory.glob("*.pcm"))
    if not pcm_files:
        raise FileNotFoundError(f"No .pcm files found in: {directory}")

    records: list[dict[str, object]] = []
    for file_path in pcm_files:
        dtype = detect_dtype(file_path)
        raw = np.fromfile(file_path, dtype=dtype).astype(np.float64)
        processed = process_signal_array(
            raw,
            threshold=threshold,
            low_threshold=low_threshold,
            high_global_sigma=high_global_sigma,
            high_local_sigma=high_local_sigma,
        )

        x, x_label = build_axis(raw.size, fs)
        records.append(
            {
                "name": file_path.stem,
                "dtype": dtype,
                **processed,
                "x": x,
                "x_label": x_label,
            }
        )

    rows = len(records)
    fig, axes = plt.subplots(rows, 1, figsize=(17, max(4 * rows, 8)), constrained_layout=True)
    axes = np.atleast_1d(axes)

    for row, record in enumerate(records):
        raw = np.asarray(record["raw"], dtype=np.float64)
        cleaned = np.asarray(record["cleaned"], dtype=np.float64)
        median_smoothed = np.asarray(record["median_smoothed"], dtype=np.float64)
        trend = np.asarray(record["trend"], dtype=np.float64)
        low_mask = np.asarray(record["low_mask"], dtype=bool)
        spike_mask = np.asarray(record["spike_mask"], dtype=bool)
        high_mask = np.asarray(record["high_mask"], dtype=bool)
        plateau_mask = np.asarray(record["plateau_mask"], dtype=bool)
        residual_mask = np.asarray(record["residual_mask"], dtype=bool)
        mask = np.asarray(record["mask"], dtype=bool)
        x = np.asarray(record["x"], dtype=np.float64)

        ax_signal = axes[row]
        ax_signal.plot(x, raw, color="#C44E52", linewidth=0.55, alpha=0.25, label="Raw")
        ax_signal.plot(x, cleaned, color="#4C72B0", linewidth=0.8, alpha=0.85, label="Interpolated")
        ax_signal.plot(x, median_smoothed, color="#64B5CD", linewidth=0.9, alpha=0.9, label="Median-smoothed")
        ax_signal.plot(x, trend, color="#55A868", linewidth=1.6, label="Smoothed")
        if np.any(low_mask):
            ax_signal.scatter(
                x[low_mask],
                raw[low_mask],
                color="#937860",
                s=7,
                alpha=0.55,
                label="Filtered near-zero",
            )
        if np.any(spike_mask):
            ax_signal.scatter(
                x[spike_mask],
                raw[spike_mask],
                color="#DD8452",
                s=7,
                alpha=0.65,
                label="Filtered spikes",
            )
        if np.any(high_mask):
            ax_signal.scatter(
                x[high_mask],
                raw[high_mask],
                color="#CC78BC",
                s=8,
                alpha=0.7,
                label="Filtered high bursts",
            )
        if np.any(plateau_mask):
            ax_signal.scatter(
                x[plateau_mask],
                raw[plateau_mask],
                color="#7A68A6",
                s=8,
                alpha=0.65,
                label="Filtered high plateaus",
            )
        if np.any(residual_mask):
            ax_signal.scatter(
                x[residual_mask],
                raw[residual_mask],
                color="#C9A227",
                s=8,
                alpha=0.7,
                label="Filtered residual spikes",
            )
        ax_signal.set_title(f"{record['name']} | dtype={record['dtype']}")
        ax_signal.set_xlabel(record["x_label"])
        ax_signal.set_ylabel("Amplitude")
        ax_signal.grid(alpha=0.25)
        ax_signal.legend(loc="upper right")
        add_time_ruler_ticks(ax_signal, fs=fs)
        add_frame_axis(ax_signal, fs=fs, video_fps=video_fps)

        removed_ratio = mask.mean() * 100
        summary = (
            f"raw\n{summarize(raw)}\n\n"
            f"cleaned\n{summarize(cleaned)}\n\n"
            f"near-zero={low_mask.sum():,} ({low_mask.mean() * 100:.2f}%)\n"
            f"spikes={spike_mask.sum():,} ({spike_mask.mean() * 100:.2f}%)\n"
            f"high={high_mask.sum():,} ({high_mask.mean() * 100:.2f}%)\n"
            f"plateau={plateau_mask.sum():,} ({plateau_mask.mean() * 100:.2f}%)\n"
            f"residual={residual_mask.sum():,} ({residual_mask.mean() * 100:.2f}%)\n"
            f"total filtered={mask.sum():,} ({removed_ratio:.2f}%)"
        )
        ax_signal.text(
            0.01,
            0.98,
            summary,
            transform=ax_signal.transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.78, "edgecolor": "#BBBBBB"},
        )

    output_path = directory / "signals_cleaned_overview_seconds_frames.png"
    fig.suptitle("PCM Signal Overview After Outlier Filtering", fontsize=16)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")

    compare_fig, compare_ax = plt.subplots(figsize=(14, 6), constrained_layout=True)
    for record in records:
        trend = np.asarray(record["trend"], dtype=np.float64)
        compare_ax.plot(
            record["x"],
            trend - np.nanmedian(trend),
            linewidth=1.2,
            label=record["name"],
        )
    compare_ax.set_title("Median-centered Trend Comparison After Outlier Filtering")
    compare_ax.set_xlabel(records[0]["x_label"])
    compare_ax.set_ylabel("Median-centered Smoothed Signal")
    compare_ax.grid(alpha=0.25)
    compare_ax.legend()
    add_time_ruler_ticks(compare_ax, fs=fs)
    add_frame_axis(compare_ax, fs=fs, video_fps=video_fps)
    compare_output_path = directory / "signals_cleaned_trend_comparison_seconds_frames.png"
    compare_fig.savefig(compare_output_path, dpi=180, bbox_inches="tight")

    print(f"Saved cleaned overview: {output_path}")
    print(f"Saved cleaned trend comparison: {compare_output_path}")
    for record in records:
        low_mask = np.asarray(record["low_mask"], dtype=bool)
        spike_mask = np.asarray(record["spike_mask"], dtype=bool)
        high_mask = np.asarray(record["high_mask"], dtype=bool)
        plateau_mask = np.asarray(record["plateau_mask"], dtype=bool)
        residual_mask = np.asarray(record["residual_mask"], dtype=bool)
        mask = np.asarray(record["mask"], dtype=bool)
        print(
            f"{record['name']}: near-zero {low_mask.sum()} ({low_mask.mean() * 100:.2f}%), "
            f"spikes {spike_mask.sum()} ({spike_mask.mean() * 100:.2f}%), "
            f"high {high_mask.sum()} ({high_mask.mean() * 100:.2f}%), "
            f"plateau {plateau_mask.sum()} ({plateau_mask.mean() * 100:.2f}%), "
            f"residual {residual_mask.sum()} ({residual_mask.mean() * 100:.2f}%), "
            f"total {mask.sum()} ({mask.mean() * 100:.2f}%)"
        )

    if show:
        plt.show()
    else:
        plt.close(fig)
        plt.close(compare_fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize PCM signals with outlier filtering and interpolation.")
    parser.add_argument(
        "--dir",
        type=Path,
        default=DEFAULT_DIR,
        help="Directory containing .pcm files.",
    )
    parser.add_argument(
        "--fs",
        type=float,
        default=None,
        help="Sampling rate. If provided, x-axis uses seconds and spectrum uses Hz.",
    )
    parser.add_argument(
        "--video-fps",
        type=float,
        default=None,
        help="Video frame rate for the top x-axis frame labels.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=12.0,
        help="Robust sigma threshold for spike removal.",
    )
    parser.add_argument(
        "--low-threshold",
        type=float,
        default=1e-3,
        help="Absolute amplitude threshold below which samples are treated as sensor dropouts.",
    )
    parser.add_argument(
        "--high-global-sigma",
        type=float,
        default=8.0,
        help="Global robust sigma threshold for filtering abnormally high segments.",
    )
    parser.add_argument(
        "--high-local-sigma",
        type=float,
        default=12.0,
        help="Local residual sigma threshold for filtering abnormally high segments.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save figures without opening a window.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot_overview(
        directory=args.dir,
        fs=args.fs,
        video_fps=args.video_fps,
        show=not args.no_show,
        threshold=args.threshold,
        low_threshold=args.low_threshold,
        high_global_sigma=args.high_global_sigma,
        high_local_sigma=args.high_local_sigma,
    )


if __name__ == "__main__":
    main()
