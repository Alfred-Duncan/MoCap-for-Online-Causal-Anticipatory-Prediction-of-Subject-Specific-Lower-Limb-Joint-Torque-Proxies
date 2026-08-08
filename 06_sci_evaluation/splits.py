from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sci_common import (
    COARSE_PHASES,
    EMG_FS,
    FEATURE_LOOKBACK_MS,
    OVERLAP_SAMPLES,
    PURGE_GAP_SEC,
    RESULTS_DIR,
    SEED,
    SPLITS_DIR,
    STRIDE_MS,
    WINDOW_MS,
    ensure_dirs,
    load_pcm_channels,
    load_segments,
)


MAX_HORIZON_MS = 200


def minimum_block_samples() -> int:
    return int(round((WINDOW_MS + FEATURE_LOOKBACK_MS + MAX_HORIZON_MS) / 1000 * EMG_FS)) + 1


def adaptive_purge_samples(start: int, end: int, requested_purge_samples: int) -> int:
    n = end - start + 1
    min_purge = int(round((WINDOW_MS + MAX_HORIZON_MS) / 1000 * EMG_FS))
    return max(min_purge, min(requested_purge_samples, int(round(0.15 * n))))


def split_episode_blocks(start: int, end: int, requested_purge_samples: int) -> tuple[list[tuple[str, int, int]], int, str]:
    n = end - start + 1
    if n <= 0:
        return [], 0, "empty episode"
    purge_samples = adaptive_purge_samples(start, end, requested_purge_samples)
    min_block = minimum_block_samples()
    available = n - 2 * purge_samples
    if available < 3 * min_block:
        return [], purge_samples, (
            f"not evaluable under strict holdout: duration={n / EMG_FS:.3f}s, "
            f"available_after_purge={available / EMG_FS:.3f}s, "
            f"minimum_required={3 * min_block / EMG_FS:.3f}s"
        )
    train_len = max(min_block, int(round(0.60 * available)))
    val_len = max(min_block, int(round(0.20 * available)))
    test_len = available - train_len - val_len
    if test_len < min_block:
        deficit = min_block - test_len
        take_train = min(deficit, max(0, train_len - min_block))
        train_len -= take_train
        deficit -= take_train
        take_val = min(deficit, max(0, val_len - min_block))
        val_len -= take_val
        test_len += take_train + take_val
    if test_len < min_block:
        return [], purge_samples, "not evaluable under strict holdout after adaptive allocation"
    train_end = start + train_len - 1
    purge1_start = train_end + 1
    purge1_end = min(end, purge1_start + purge_samples - 1)
    val_start = purge1_end + 1
    val_end = val_start + val_len - 1
    purge2_start = val_end + 1
    purge2_end = min(end, purge2_start + purge_samples - 1)
    test_start = purge2_end + 1
    test_end = min(end, test_start + test_len - 1)
    blocks = []
    if train_end >= start:
        blocks.append(("train", start, min(train_end, end)))
    if val_end >= val_start and val_start <= end:
        blocks.append(("val", val_start, min(val_end, end)))
    if test_start <= end:
        blocks.append(("test", test_start, test_end))
    return [(split, s, e) for split, s, e in blocks if e >= s], purge_samples, "ok"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate leakage-safe episode/block split manifests.")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--purge-gap-sec", type=float, default=PURGE_GAP_SEC)
    args = parser.parse_args()

    ensure_dirs()
    raw, _ = load_pcm_channels()
    segments = load_segments()
    sample_count = min(raw.shape[1], OVERLAP_SAMPLES, int(segments["end_sample"].max()) + 1)
    purge_samples = int(round(args.purge_gap_sec * EMG_FS))

    episodes = segments.reset_index(drop=True).copy()
    episodes.insert(0, "episode_id", np.arange(len(episodes)))
    manifest_rows: list[dict[str, object]] = []
    feasibility_notes: list[dict[str, object]] = []
    rng = np.random.default_rng(args.seed)

    for coarse in COARSE_PHASES:
        eps = episodes[episodes["coarse_phase"] == coarse].copy()
        if eps.empty:
            continue
        if len(eps) >= 3:
            ids = eps["episode_id"].to_numpy()
            rng.shuffle(ids)
            n = len(ids)
            n_train = max(1, int(round(0.60 * n)))
            n_val = max(1, int(round(0.20 * n)))
            if n_train + n_val >= n:
                n_train = max(1, n - 2)
                n_val = 1
            assignment = {}
            for eid in ids[:n_train]:
                assignment[int(eid)] = "train"
            for eid in ids[n_train : n_train + n_val]:
                assignment[int(eid)] = "val"
            for eid in ids[n_train + n_val :]:
                assignment[int(eid)] = "test"
            for _, row in eps.iterrows():
                s = max(0, int(row["start_sample"]))
                e = min(sample_count - 1, int(row["end_sample"]))
                manifest_rows.append(
                    {
                        "episode_id": int(row["episode_id"]),
                        "block_id": f"ep{int(row['episode_id']):03d}_full",
                        "split": assignment[int(row["episode_id"])],
                        "split_strategy": "episode_group",
                        "coarse_phase": row["coarse_phase"],
                        "fine_phase": row["fine_phase"],
                        "start_sample": s,
                        "end_sample": e,
                        "start_sec": s / EMG_FS,
                        "end_sec": (e + 1) / EMG_FS,
                        "duration_sec": (e - s + 1) / EMG_FS,
                        "purge_gap_sec": args.purge_gap_sec,
                    }
                )
        else:
            for _, row in eps.iterrows():
                s = max(0, int(row["start_sample"]))
                e = min(sample_count - 1, int(row["end_sample"]))
                blocks, used_purge, note = split_episode_blocks(s, e, purge_samples)
                if not blocks:
                    feasibility_notes.append(
                        {
                            "coarse_phase": coarse,
                            "episode_id": int(row["episode_id"]),
                            "fine_phase": row["fine_phase"],
                            "duration_sec": (e - s + 1) / EMG_FS,
                            "strategy": "purged_blocked_within_episode",
                            "status": note,
                            "purge_gap_sec": used_purge / EMG_FS if used_purge else 0.0,
                        }
                    )
                for split, bs, be in blocks:
                    manifest_rows.append(
                        {
                            "episode_id": int(row["episode_id"]),
                            "block_id": f"ep{int(row['episode_id']):03d}_{split}",
                            "split": split,
                            "split_strategy": "purged_blocked_within_episode",
                            "coarse_phase": row["coarse_phase"],
                            "fine_phase": row["fine_phase"],
                            "start_sample": bs,
                            "end_sample": be,
                            "start_sec": bs / EMG_FS,
                            "end_sec": (be + 1) / EMG_FS,
                            "duration_sec": (be - bs + 1) / EMG_FS,
                            "purge_gap_sec": used_purge / EMG_FS,
                        }
                    )
                if blocks:
                    feasibility_notes.append(
                        {
                            "coarse_phase": coarse,
                            "episode_id": int(row["episode_id"]),
                            "fine_phase": row["fine_phase"],
                            "duration_sec": (e - s + 1) / EMG_FS,
                            "strategy": "purged_blocked_within_episode",
                            "status": "strict holdout evaluable",
                            "purge_gap_sec": used_purge / EMG_FS,
                        }
                    )

    split_manifest = pd.DataFrame(manifest_rows).sort_values(["start_sample", "end_sample"]).reset_index(drop=True)
    split_manifest.to_csv(SPLITS_DIR / "split_manifest.csv", index=False, encoding="utf-8-sig")

    sample_map = pd.DataFrame(
        {
            "sample": np.arange(sample_count, dtype=np.int32),
            "split": "purge",
            "episode_id": -1,
            "coarse_phase": "purge",
            "source_coarse_phase": "unknown",
            "purge_owner_phase": "unknown",
        }
    )
    for _, row in episodes.iterrows():
        s = max(0, int(row["start_sample"]))
        e = min(sample_count - 1, int(row["end_sample"]))
        if e >= s:
            sample_map.loc[s:e, "episode_id"] = int(row["episode_id"])
            sample_map.loc[s:e, "source_coarse_phase"] = row["coarse_phase"]
            sample_map.loc[s:e, "purge_owner_phase"] = row["coarse_phase"]
    for _, row in split_manifest.iterrows():
        s = int(row["start_sample"])
        e = int(row["end_sample"])
        sample_map.loc[s:e, "split"] = row["split"]
        sample_map.loc[s:e, "episode_id"] = int(row["episode_id"])
        sample_map.loc[s:e, "coarse_phase"] = row["coarse_phase"]
        sample_map.loc[s:e, "source_coarse_phase"] = row["coarse_phase"]
        sample_map.loc[s:e, "purge_owner_phase"] = ""
    sample_map.to_csv(SPLITS_DIR / "split_sample_map.csv", index=False, encoding="utf-8-sig")

    feasibility = []
    for phase in COARSE_PHASES:
        row = {"coarse_phase": phase}
        for split in ["train", "val", "test", "purge"]:
            count = int(((sample_map["source_coarse_phase"] == phase) & (sample_map["split"] == split)).sum())
            row[f"{split}_duration_sec"] = count / EMG_FS
        row["total_mapped_duration_sec"] = sum(row[f"{split}_duration_sec"] for split in ["train", "val", "test", "purge"])
        feasibility.append(row)
    feasibility_df = pd.DataFrame(feasibility)
    feasibility_df.to_csv(SPLITS_DIR / "split_feasibility.csv", index=False, encoding="utf-8-sig")
    note_df = pd.DataFrame(feasibility_notes)
    if not note_df.empty:
        note_df.to_csv(SPLITS_DIR / "rare_activity_split_notes.csv", index=False, encoding="utf-8-sig")
        note_df.to_csv(RESULTS_DIR / "rare_activity_split_notes.csv", index=False, encoding="utf-8-sig")
    report_lines = [
        "# Split Feasibility Report",
        "",
        "Complete episodes are used as groups when a coarse phase has at least three episodes.",
        "Phases with fewer episodes use purged blocked within-episode splits.",
        f"Adaptive purge rule: max({(WINDOW_MS + MAX_HORIZON_MS) / 1000:.3f} s, min({args.purge_gap_sec:.3f} s, 15% of episode duration)).",
        f"Minimum non-purge block length for strict windows: {minimum_block_samples() / EMG_FS:.3f} s.",
        "Episodes that cannot support train/val/test after purge are marked not evaluable under strict holdout.",
        "",
        "## Split Durations",
        "",
        feasibility_df.to_markdown(index=False),
    ]
    if not note_df.empty:
        report_lines.extend(["", "## Rare Activity Notes", "", note_df.to_markdown(index=False)])
    (SPLITS_DIR / "split_feasibility_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Saved split manifest: {SPLITS_DIR / 'split_manifest.csv'}")
    print(f"Saved sample map: {SPLITS_DIR / 'split_sample_map.csv'}")


if __name__ == "__main__":
    main()
