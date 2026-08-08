from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_pcm_signals as emg_tools


DEFAULT_EMG_DIR = Path(
    "E:/Alfred/Desktop/"
    "\u65b0\u5b66\u671f\u52a8\u529b\u5b66\u4efb\u52a1/"
    "\u8dd1\u6b65\u673a\u6d4b\u8bd5/"
    "\u7535\u4fe1\u53f7"
)
DEFAULT_KINEMATICS_CSV = Path(
    "E:/Alfred/Desktop/"
    "\u65b0\u5b66\u671f\u52a8\u529b\u5b66\u4efb\u52a1/"
    "\u8dd1\u6b65\u673a\u6d4b\u8bd5/"
    "sam2_workflow/tracking_results_sam2_markers_merged/"
    "paired_subset_20260504_135636/approx_3d_right_leg/"
    "approx_3d_right_leg_filled.csv"
)
RIGHT_EMG_FILES = (
    "blue_right_Gastrocnemius muscle.pcm",
    "bule_ftf_right_Peroneus longus.pcm",
)


@dataclass
class SignalBundle:
    name: str
    time_s: np.ndarray
    feature: np.ndarray
    aux: dict[str, np.ndarray]


@dataclass
class ReferenceWindow:
    start: int
    length: int
    label: str
    weight: float


def zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    mean = np.nanmean(values)
    std = np.nanstd(values)
    if not np.isfinite(std) or std == 0:
        return np.zeros_like(values)
    return (values - mean) / std


def smooth_mean(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) < window:
        return values.copy()
    kernel = np.ones(window, dtype=np.float64)
    valid = np.isfinite(values).astype(np.float64)
    summed = np.convolve(np.nan_to_num(values, nan=0.0), kernel, mode="same")
    weights = np.convolve(valid, kernel, mode="same")
    result = np.full_like(values, np.nan, dtype=np.float64)
    mask = weights > 0
    result[mask] = summed[mask] / weights[mask]
    return result


def rolling_std(values: np.ndarray, window: int) -> np.ndarray:
    mean = smooth_mean(values, window)
    mean_sq = smooth_mean(values**2, window)
    return np.sqrt(np.maximum(mean_sq - mean**2, 0.0))


def rhythmic_component(values: np.ndarray, short_window: int, long_window: int) -> np.ndarray:
    return smooth_mean(values, short_window) - smooth_mean(values, long_window)


def safe_interp_nans(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).copy()
    finite = np.isfinite(values)
    if finite.sum() < 2:
        return np.nan_to_num(values, nan=0.0)
    idx = np.arange(len(values))
    values[~finite] = np.interp(idx[~finite], idx[finite], values[finite])
    return values


def resample_to_fps(values: np.ndarray, src_fs: float, dst_fps: float) -> np.ndarray:
    duration_s = (len(values) - 1) / src_fs
    dst_n = int(round(duration_s * dst_fps)) + 1
    src_t = np.arange(len(values), dtype=np.float64) / src_fs
    dst_t = np.arange(dst_n, dtype=np.float64) / dst_fps
    return np.interp(dst_t, src_t, safe_interp_nans(values))


def compute_joint_angle(p1: np.ndarray, center: np.ndarray, p2: np.ndarray) -> np.ndarray:
    v1 = p1 - center
    v2 = p2 - center
    denom = np.maximum(np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1), 1e-9)
    cos = np.clip(np.sum(v1 * v2, axis=1) / denom, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def load_kinematics(csv_path: Path, video_fps: float) -> SignalBundle:
    df = pd.read_csv(csv_path)
    pts = {
        marker: df[[f"{marker}_X_mm", f"{marker}_Y_mm", f"{marker}_Z_mm"]].to_numpy(dtype=np.float64)
        for marker in "ABCD"
    }

    d_speed = np.r_[0.0, np.linalg.norm(np.diff(pts["D"], axis=0), axis=1)]
    c_speed = np.r_[0.0, np.linalg.norm(np.diff(pts["C"], axis=0), axis=1)]
    knee_angle = compute_joint_angle(pts["A"], pts["B"], pts["C"])
    ankle_angle = compute_joint_angle(pts["B"], pts["C"], pts["D"])
    d_z = pts["D"][:, 2]
    c_z = pts["C"][:, 2]

    d_z_rhythm = rhythmic_component(d_z, 15, 121)
    c_z_rhythm = rhythmic_component(c_z, 15, 121)
    knee_rhythm = rhythmic_component(knee_angle, 15, 121)
    ankle_rhythm = rhythmic_component(ankle_angle, 15, 121)
    speed_energy = smooth_mean(d_speed, 31)
    shank_speed_energy = smooth_mean(c_speed, 31)
    knee_var = rolling_std(knee_angle, 60)
    foot_var = rolling_std(d_z, 60)

    motion_feature = (
        zscore(foot_var)
        + zscore(rolling_std(c_z, 60))
        + zscore(knee_var)
        + zscore(speed_energy)
        + 0.5 * zscore(shank_speed_energy)
        + 0.5 * zscore(rolling_std(ankle_angle, 60))
        + 0.75 * zscore(d_z_rhythm)
        + 0.75 * zscore(knee_rhythm)
    )
    motion_feature = smooth_mean(motion_feature, 61)

    time_s = np.arange(len(df), dtype=np.float64) / video_fps
    return SignalBundle(
        name="kinematics",
        time_s=time_s,
        feature=zscore(motion_feature),
        aux={
            "D_z_mm": d_z,
            "C_z_mm": c_z,
            "D_speed": d_speed,
            "C_speed": c_speed,
            "knee_angle_deg": knee_angle,
            "ankle_angle_deg": ankle_angle,
            "d_z_rhythm": d_z_rhythm,
            "c_z_rhythm": c_z_rhythm,
            "knee_rhythm": knee_rhythm,
            "ankle_rhythm": ankle_rhythm,
            "speed_energy": speed_energy,
            "shank_speed_energy": shank_speed_energy,
            "knee_var": knee_var,
            "foot_var": foot_var,
        },
    )


def clean_emg(raw: np.ndarray) -> np.ndarray:
    low_mask = emg_tools.detect_low_signal(raw, low_threshold=1e-3)
    stage1 = emg_tools.interpolate_masked(raw, low_mask)
    spike_mask = emg_tools.detect_outliers(stage1, threshold=12.0)
    stage2 = emg_tools.interpolate_masked(stage1, spike_mask)
    high_mask = emg_tools.detect_high_segments(stage2, global_sigma_threshold=8.0, local_sigma_threshold=12.0)
    stage3 = emg_tools.interpolate_masked(stage2, high_mask)
    plateau_mask = emg_tools.detect_high_plateaus(stage3)
    stage4 = emg_tools.interpolate_masked(stage3, plateau_mask)
    residual_mask = emg_tools.detect_residual_spikes(stage4)
    full_mask = emg_tools.expand_mask(low_mask | spike_mask | high_mask | plateau_mask | residual_mask, radius=3)
    return emg_tools.interpolate_masked(raw, full_mask, max_gap=24)


def load_emg_feature(emg_dir: Path, emg_fs: float, video_fps: float) -> SignalBundle:
    channel_features: dict[str, np.ndarray] = {}

    for file_name in RIGHT_EMG_FILES:
        raw = np.fromfile(emg_dir / file_name, dtype=np.float64)
        cleaned = safe_interp_nans(clean_emg(raw))

        rectified = np.abs(cleaned - np.nanmedian(cleaned))
        envelope = smooth_mean(rectified, int(emg_fs * 0.20))
        modulation = rolling_std(cleaned, int(emg_fs * 1.0))
        slope_energy = smooth_mean(np.abs(np.diff(cleaned, prepend=cleaned[0])), int(emg_fs * 0.30))
        rhythmic = rhythmic_component(cleaned, int(emg_fs * 0.20), int(emg_fs * 1.50))
        rhythmic_energy = smooth_mean(np.abs(rhythmic), int(emg_fs * 0.50))

        composite = (
            zscore(envelope)
            + zscore(modulation)
            + 0.5 * zscore(slope_energy)
            + 0.75 * zscore(rhythmic_energy)
        )

        short_name = "gastrocnemius" if "Gastrocnemius" in file_name else "peroneus_longus"
        channel_features[short_name] = zscore(resample_to_fps(composite, src_fs=emg_fs, dst_fps=video_fps))
        channel_features[f"{short_name}_envelope"] = zscore(
            resample_to_fps(envelope, src_fs=emg_fs, dst_fps=video_fps)
        )
        channel_features[f"{short_name}_modulation"] = zscore(
            resample_to_fps(modulation, src_fs=emg_fs, dst_fps=video_fps)
        )
        channel_features[f"{short_name}_rhythmic"] = zscore(
            resample_to_fps(rhythmic_energy, src_fs=emg_fs, dst_fps=video_fps)
        )

    common_len = min(len(values) for values in channel_features.values())
    for key in list(channel_features):
        channel_features[key] = channel_features[key][:common_len]

    composite_mean = zscore(
        np.mean(np.vstack([channel_features["gastrocnemius"], channel_features["peroneus_longus"]]), axis=0)
    )
    channel_features["composite_mean"] = composite_mean
    time_s = np.arange(len(composite_mean), dtype=np.float64) / video_fps

    return SignalBundle(
        name="right_emg",
        time_s=time_s,
        feature=composite_mean,
        aux=channel_features,
    )


def find_walking_onset(feature: np.ndarray, fps: float, baseline_s: float, search_start_s: float, search_end_s: float) -> tuple[int, float]:
    baseline_n = int(round(baseline_s * fps))
    start_n = int(round(search_start_s * fps))
    end_n = min(len(feature), int(round(search_end_s * fps)))
    signal = smooth_mean(feature, int(round(fps * 1.5)))

    baseline = np.nanmedian(signal[:baseline_n])
    later = np.nanmedian(signal[start_n:end_n])
    threshold = baseline + 0.30 * (later - baseline)

    idx = np.flatnonzero(signal > threshold)
    onset = int(idx[0]) if len(idx) else 0
    return onset, onset / fps


def pick_stable_windows(feature: np.ndarray, fps: float, start_s: float, end_s: float, window_s: float, min_gap_s: float, top_k: int) -> list[ReferenceWindow]:
    window = int(round(window_s * fps))
    step = int(round(1.0 * fps))
    start = max(0, int(round(start_s * fps)))
    end = min(len(feature) - window, int(round(end_s * fps)))
    candidates: list[tuple[float, int]] = []
    for s in range(start, max(start, end) + 1, step):
        seg = feature[s : s + window]
        energy = float(np.std(seg))
        centered = seg - np.mean(seg)
        ac = np.correlate(centered, centered, mode="full")[len(centered) - 1 :]
        ac = ac / (ac[0] if ac[0] else 1.0)
        periodicity = float(np.max(ac[int(0.33 * fps) : int(1.33 * fps)]))
        candidates.append((energy * periodicity, s))

    candidates.sort(reverse=True)
    picked: list[ReferenceWindow] = []
    min_gap = int(round(min_gap_s * fps))
    for score, s in candidates:
        if all(abs(s - item.start) >= min_gap for item in picked):
            picked.append(ReferenceWindow(start=s, length=window, label=f"stable_{len(picked)+1}", weight=1.0))
        if len(picked) >= top_k:
            break
    return picked


def build_reference_windows(kinematics: SignalBundle, fps: float) -> list[ReferenceWindow]:
    onset_frame, _ = find_walking_onset(
        kinematics.feature,
        fps=fps,
        baseline_s=8.0,
        search_start_s=10.0,
        search_end_s=40.0,
    )

    start_window = ReferenceWindow(
        start=max(0, onset_frame - int(round(6.0 * fps))),
        length=int(round(24.0 * fps)),
        label="start_transition",
        weight=1.4,
    )

    stable_windows = pick_stable_windows(
        kinematics.feature,
        fps=fps,
        start_s=max(30.0, start_window.start / fps + 20.0),
        end_s=max(30.0, kinematics.time_s[-1] - 40.0),
        window_s=10.0,
        min_gap_s=18.0,
        top_k=3,
    )

    end_window = ReferenceWindow(
        start=max(0, len(kinematics.feature) - int(round(30.0 * fps))),
        length=int(round(30.0 * fps)),
        label="end_pattern",
        weight=1.6,
    )

    return [start_window, *stable_windows, end_window]


def score_alignment(
    emg_bundle: SignalBundle,
    kin_bundle: SignalBundle,
    video_fps: float,
    min_start_sec: float = 0.0,
    max_start_sec: float | None = 12.0,
) -> list[dict[str, float]]:
    window = len(kin_bundle.feature)
    max_start = len(emg_bundle.feature) - window
    if max_start < 0:
        raise ValueError("EMG signal is shorter than the kinematics window under current sampling assumptions.")
    start_lo = max(0, int(round(min_start_sec * video_fps)))
    start_hi = max_start if max_start_sec is None else min(max_start, int(round(max_start_sec * video_fps)))
    if start_hi < start_lo:
        raise ValueError("Requested start search range is invalid under current EMG/video lengths.")

    kin = zscore(kin_bundle.feature)
    kin_diff = zscore(np.diff(kin, prepend=kin[0]))
    kin_energy = zscore(rolling_std(kin, int(round(video_fps * 2.0))))
    kin_bank = {
        "composite": kin,
        "d_z_rhythm": zscore(kin_bundle.aux["d_z_rhythm"]),
        "c_z_rhythm": zscore(kin_bundle.aux["c_z_rhythm"]),
        "knee_rhythm": zscore(kin_bundle.aux["knee_rhythm"]),
        "ankle_rhythm": zscore(kin_bundle.aux["ankle_rhythm"]),
        "speed_energy": zscore(kin_bundle.aux["speed_energy"]),
        "foot_var": zscore(kin_bundle.aux["foot_var"]),
        "knee_var": zscore(kin_bundle.aux["knee_var"]),
    }
    emg_bank = {key: np.asarray(value, dtype=np.float64) for key, value in emg_bundle.aux.items() if len(value) >= window}
    reference_windows = build_reference_windows(kin_bundle, fps=video_fps)

    scores: list[dict[str, float]] = []
    for start in range(start_lo, start_hi + 1):
        seg = zscore(emg_bundle.feature[start : start + window])
        seg_diff = zscore(np.diff(seg, prepend=seg[0]))
        seg_energy = zscore(rolling_std(seg, int(round(video_fps * 2.0))))

        corr = float(np.corrcoef(seg, kin)[0, 1])
        diff_corr = float(np.corrcoef(seg_diff, kin_diff)[0, 1])
        energy_corr = float(np.corrcoef(seg_energy, kin_energy)[0, 1])

        pair_scores: list[float] = []
        for kin_name in ("d_z_rhythm", "c_z_rhythm", "knee_rhythm", "ankle_rhythm", "speed_energy", "foot_var"):
            pair_scores.append(abs(float(np.corrcoef(seg, kin_bank[kin_name])[0, 1])))
        for emg_name in ("gastrocnemius", "peroneus_longus", "gastrocnemius_rhythmic", "peroneus_longus_rhythmic"):
            pair_seg = zscore(emg_bank[emg_name][start : start + window])
            pair_scores.append(abs(float(np.corrcoef(pair_seg, kin_bank["composite"])[0, 1])))

        consensus = float(np.mean(sorted(pair_scores, reverse=True)[:6]))
        staged_sum = 0.0
        staged_weight = 0.0
        for ref in reference_windows:
            ks = ref.start
            ke = ref.start + ref.length
            es = start + ks
            ee = es + ref.length
            if ee > len(emg_bundle.feature):
                continue

            kseg = zscore(kin_bundle.feature[ks:ke])
            eseg = zscore(emg_bundle.feature[es:ee])
            kd = zscore(np.diff(kseg, prepend=kseg[0]))
            ed = zscore(np.diff(eseg, prepend=eseg[0]))
            keg = zscore(rolling_std(kseg, int(round(video_fps * 2.0))))
            eeg = zscore(rolling_std(eseg, int(round(video_fps * 2.0))))

            local_score = (
                0.20 * float(np.corrcoef(eseg, kseg)[0, 1])
                + 0.35 * float(np.corrcoef(ed, kd)[0, 1])
                + 0.35 * float(np.corrcoef(eeg, keg)[0, 1])
                + 0.10 * abs(float(np.corrcoef(eseg, kseg)[0, 1]))
            )
            staged_sum += ref.weight * local_score
            staged_weight += ref.weight

        staged_score = staged_sum / staged_weight if staged_weight else -1.0
        score = 0.10 * corr + 0.15 * diff_corr + 0.15 * energy_corr + 0.25 * consensus + 0.35 * staged_score

        scores.append(
            {
                "score": score,
                "corr": corr,
                "diff_corr": diff_corr,
                "energy_corr": energy_corr,
                "consensus_corr": consensus,
                "staged_score": staged_score,
                "start_frame_60fps": float(start),
                "start_sec": start / video_fps,
                "start_sample_1000hz": start * (1000.0 / video_fps),
            }
        )

    scores.sort(key=lambda row: row["score"], reverse=True)
    return scores


def make_plots(output_dir: Path, kinematics: SignalBundle, emg: SignalBundle, scores: list[dict[str, float]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    top = scores[:3]
    best = top[0]
    best_start = int(round(best["start_frame_60fps"]))
    window = len(kinematics.feature)
    best_seg = emg.feature[best_start : best_start + window]

    fig, axes = plt.subplots(4, 1, figsize=(16, 14), constrained_layout=True)

    ax = axes[0]
    ax.plot(kinematics.time_s, zscore(kinematics.aux["D_z_mm"]), linewidth=0.9, label="D_z")
    ax.plot(kinematics.time_s, zscore(kinematics.aux["C_z_mm"]), linewidth=0.9, label="C_z")
    ax.plot(kinematics.time_s, zscore(kinematics.aux["knee_angle_deg"]), linewidth=0.9, label="Knee angle")
    ax.plot(kinematics.time_s, kinematics.feature, color="black", linewidth=1.4, label="Composite feature")
    ax.set_title("Kinematics Features")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Z-score")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")

    ax = axes[1]
    ax.plot(emg.time_s, emg.aux["gastrocnemius"], linewidth=0.9, label="Right gastrocnemius")
    ax.plot(emg.time_s, emg.aux["peroneus_longus"], linewidth=0.9, label="Right peroneus longus")
    ax.plot(emg.time_s, emg.feature, color="black", linewidth=1.4, label="Composite feature")
    for rank, row in enumerate(top, start=1):
        ax.axvline(row["start_sec"], linestyle="--", linewidth=1.1, label=f"Candidate {rank}: {row['start_sec']:.2f}s")
    ax.set_title("EMG Features")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Z-score")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")

    ax = axes[2]
    x = np.array([row["start_sec"] for row in scores], dtype=np.float64)
    ax.plot(x, [row["score"] for row in scores], linewidth=1.2, label="Total score")
    ax.plot(x, [row["corr"] for row in scores], linewidth=0.9, alpha=0.7, label="Raw corr")
    ax.plot(x, [row["diff_corr"] for row in scores], linewidth=0.9, alpha=0.7, label="Derivative corr")
    ax.plot(x, [row["energy_corr"] for row in scores], linewidth=0.9, alpha=0.7, label="Energy corr")
    ax.plot(x, [row["consensus_corr"] for row in scores], linewidth=0.9, alpha=0.7, label="Consensus corr")
    for rank, row in enumerate(top, start=1):
        ax.axvline(row["start_sec"], linestyle="--", linewidth=1.0, label=f"Candidate {rank}")
    ax.set_title("Alignment Score vs EMG Start Time")
    ax.set_xlabel("EMG Start Time (s)")
    ax.set_ylabel("Score")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", ncol=2)

    ax = axes[3]
    ax.plot(kinematics.time_s, zscore(kinematics.feature), linewidth=1.3, label="Kinematics composite")
    ax.plot(kinematics.time_s, zscore(best_seg), linewidth=1.3, label=f"EMG composite, start={best['start_sec']:.2f}s")
    ax.set_title(
        "Best Candidate Overlay | "
        f"score={best['score']:.3f}, corr={best['corr']:.3f}, diff={best['diff_corr']:.3f}, "
        f"energy={best['energy_corr']:.3f}, consensus={best['consensus_corr']:.3f}, "
        f"staged={best['staged_score']:.3f}"
    )
    ax.set_xlabel("Window Time (s)")
    ax.set_ylabel("Z-score")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")

    fig.savefig(output_dir / "alignment_summary.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    reference_windows = build_reference_windows(kinematics, fps=60.0)
    shifted_time = emg.time_s + best["start_sec"]
    shifted_gastro = emg.aux["gastrocnemius"] + 0.0
    shifted_peroneus = emg.aux["peroneus_longus"] + 0.0
    shifted_energy = rolling_std(emg.feature, int(round(60.0 * 2.0)))
    kin_energy = rolling_std(kinematics.feature, int(round(60.0 * 2.0)))
    score_x = np.array([row["start_sec"] for row in scores], dtype=np.float64)
    score_y = np.array([row["score"] for row in scores], dtype=np.float64)

    fig2, axes2 = plt.subplots(4, 1, figsize=(16, 15), constrained_layout=True)

    ax = axes2[0]
    for ref in reference_windows:
        ax.axvspan(ref.start / 60.0, (ref.start + ref.length) / 60.0, color="#D9D9D9", alpha=0.25)
        ax.text(ref.start / 60.0, 2.6, ref.label, fontsize=9, va="top")
    ax.plot(kinematics.time_s, zscore(kinematics.feature), color="black", linewidth=1.5, label="Kinematics composite")
    ax.plot(shifted_time, zscore(emg.feature), color="#1f77b4", linewidth=1.2, label=f"Shifted EMG composite (+{best['start_sec']:.2f}s)")
    ax.axvline(best["start_sec"], color="#1f77b4", linestyle="--", linewidth=1.0, label="EMG start on kinematics timeline")
    ax.set_title("Shifted Global Overlay on Kinematics Timeline")
    ax.set_xlabel("Kinematics Time (s)")
    ax.set_ylabel("Z-score")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")

    ax = axes2[1]
    ax.plot(kinematics.time_s, zscore(kin_energy), color="black", linewidth=1.4, label="Kinematics energy")
    ax.plot(shifted_time, zscore(shifted_energy), color="#ff7f0e", linewidth=1.2, label="Shifted EMG energy")
    for ref in reference_windows:
        ax.axvspan(ref.start / 60.0, (ref.start + ref.length) / 60.0, color="#D9D9D9", alpha=0.20)
    ax.set_title(
        "Energy Comparison | "
        f"score={best['score']:.3f}, staged={best['staged_score']:.3f}, "
        f"consensus={best['consensus_corr']:.3f}"
    )
    ax.set_xlabel("Kinematics Time (s)")
    ax.set_ylabel("Energy (z-score)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")

    ax = axes2[2]
    ax.plot(shifted_time, shifted_gastro, linewidth=1.0, label="Shifted right gastrocnemius")
    ax.plot(shifted_time, shifted_peroneus, linewidth=1.0, label="Shifted right peroneus longus")
    ax.plot(kinematics.time_s, zscore(kinematics.aux["d_z_rhythm"]), linewidth=1.0, label="Kinematics D_z rhythm")
    ax.plot(kinematics.time_s, zscore(kinematics.aux["knee_rhythm"]), linewidth=1.0, label="Kinematics knee rhythm")
    ax.set_title("Rhythm References on Shared Timeline")
    ax.set_xlabel("Kinematics Time (s)")
    ax.set_ylabel("Z-score")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", ncol=2)

    ax = axes2[3]
    ax.plot(score_x, score_y, linewidth=1.2, label="Total score")
    ax.plot(score_x, [row["staged_score"] for row in scores], linewidth=1.0, alpha=0.8, label="Staged score")
    ax.plot(score_x, [row["energy_corr"] for row in scores], linewidth=1.0, alpha=0.8, label="Energy corr")
    ax.plot(score_x, [row["consensus_corr"] for row in scores], linewidth=1.0, alpha=0.8, label="Consensus corr")
    ax.axvline(best["start_sec"], color="#d62728", linestyle="--", linewidth=1.2, label=f"Best = {best['start_sec']:.2f}s")
    ax.set_title("Why This Shift Was Chosen")
    ax.set_xlabel("EMG Shift onto Kinematics Timeline (s)")
    ax.set_ylabel("Score")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", ncol=2)

    fig2.savefig(output_dir / "alignment_shifted_overlay.png", dpi=180, bbox_inches="tight")
    plt.close(fig2)


def save_scores(output_dir: Path, scores: list[dict[str, float]]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "alignment_scores_top20.csv"
    pd.DataFrame(scores[:20]).to_csv(csv_path, index=False)
    return csv_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Estimate how the 18881-frame kinematics window aligns to the EMG recording.")
    parser.add_argument("--emg-dir", type=Path, default=DEFAULT_EMG_DIR)
    parser.add_argument("--kinematics-csv", type=Path, default=DEFAULT_KINEMATICS_CSV)
    parser.add_argument("--emg-fs", type=float, default=1000.0, help="Assumed EMG sampling rate.")
    parser.add_argument("--video-fps", type=float, default=60.0, help="Kinematics video frame rate.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_KINEMATICS_CSV.parent / "emg_alignment_outputs")
    parser.add_argument("--min-start-sec", type=float, default=0.0, help="Earliest EMG start offset to search.")
    parser.add_argument(
        "--max-start-sec",
        type=float,
        default=12.0,
        help="Latest EMG start offset to search. Set to a negative value to search the full admissible range.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    kinematics = load_kinematics(args.kinematics_csv, video_fps=args.video_fps)
    emg = load_emg_feature(args.emg_dir, emg_fs=args.emg_fs, video_fps=args.video_fps)
    max_start_sec = None if args.max_start_sec < 0 else args.max_start_sec
    scores = score_alignment(
        emg,
        kinematics,
        video_fps=args.video_fps,
        min_start_sec=args.min_start_sec,
        max_start_sec=max_start_sec,
    )

    kin_onset_frame, kin_onset_s = find_walking_onset(
        kinematics.feature,
        fps=args.video_fps,
        baseline_s=8.0,
        search_start_s=12.0,
        search_end_s=60.0,
    )
    emg_onset_frame, emg_onset_s = find_walking_onset(
        emg.feature,
        fps=args.video_fps,
        baseline_s=8.0,
        search_start_s=12.0,
        search_end_s=60.0,
    )

    make_plots(args.output_dir, kinematics, emg, scores)
    scores_csv = save_scores(args.output_dir, scores)

    print(f"Kinematics frames: {len(kinematics.feature)} ({kinematics.time_s[-1]:.3f} s)")
    print(f"EMG frames at {args.video_fps:g} fps equivalent: {len(emg.feature)} ({emg.time_s[-1]:.3f} s)")
    print(
        "Search range: "
        f"{args.min_start_sec:.3f} s to "
        f"{('full admissible range' if max_start_sec is None else f'{max_start_sec:.3f} s')}"
    )
    print(f"Kinematics onset estimate: frame {kin_onset_frame}, {kin_onset_s:.3f} s")
    print(f"EMG onset estimate: frame {emg_onset_frame}, {emg_onset_s:.3f} s")
    print()
    print("Top 10 candidate EMG start offsets:")
    for idx, row in enumerate(scores[:10], start=1):
        print(
            f"{idx:2d}. start={row['start_sec']:.3f} s | "
            f"60fps frame={int(round(row['start_frame_60fps']))} | "
            f"1000Hz sample≈{int(round(row['start_sample_1000hz']))} | "
            f"score={row['score']:.4f} | corr={row['corr']:.4f} | "
            f"diff={row['diff_corr']:.4f} | energy={row['energy_corr']:.4f} | "
            f"consensus={row['consensus_corr']:.4f} | staged={row['staged_score']:.4f}"
        )

    print()
    print(f"Saved summary plot: {args.output_dir / 'alignment_summary.png'}")
    print(f"Saved top scores CSV: {scores_csv}")


if __name__ == "__main__":
    main()
