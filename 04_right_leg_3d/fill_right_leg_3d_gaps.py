from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


POINTS = ["A", "B", "C", "D"]
AXES = ["X", "Y", "Z"]


def fill_point(df: pd.DataFrame, point: str) -> tuple[pd.DataFrame, int]:
    out = df.copy()
    cols = [f"{point}_{axis}_mm" for axis in AXES]
    missing_mask = out[cols].isna().any(axis=1)
    filled_count = int(missing_mask.sum())

    for col in cols:
        series = pd.to_numeric(out[col], errors="coerce")
        out[col] = series.interpolate(method="linear", limit_direction="both")

    out[f"{point}_filled"] = missing_mask.astype(int)
    return out, filled_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Fill short 3D coordinate gaps in treadmill right-leg CSV.")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output-csv", default="")
    parser.add_argument("--output-summary", default="")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    output_csv = Path(args.output_csv) if args.output_csv else csv_path.with_name(csv_path.stem + "_filled.csv")
    output_summary = Path(args.output_summary) if args.output_summary else output_csv.with_suffix(".summary.json")

    df = pd.read_csv(csv_path)
    summary = {
        "source_csv": str(csv_path),
        "output_csv": str(output_csv),
        "points": {},
    }

    out = df.copy()
    for point in POINTS:
        out, filled_count = fill_point(out, point)
        summary["points"][point] = {
            "filled_frames": filled_count,
        }

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False, encoding="utf-8-sig")
    output_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(output_csv)
    print(output_summary)


if __name__ == "__main__":
    main()
