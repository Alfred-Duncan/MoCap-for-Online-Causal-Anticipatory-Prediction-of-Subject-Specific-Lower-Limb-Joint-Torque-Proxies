from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, r2_score, recall_score

from sci_common import JOINT_NAMES


def pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.nanstd(y_true) < 1e-12 or np.nanstd(y_pred) < 1e-12:
        return float("nan")
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def torque_metrics(df: pd.DataFrame, prediction_prefix: str = "pred") -> pd.DataFrame:
    rows = []
    joint_rows = []
    for name in JOINT_NAMES:
        y = df[f"true_{name}"].to_numpy(float)
        p = df[f"{prediction_prefix}_{name}"].to_numpy(float)
        err = p - y
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err * err)))
        rng = float(np.nanmax(y) - np.nanmin(y))
        nrmse = float(rmse / rng) if rng > 1e-12 else float("nan")
        row = {
            "joint": name,
            "MAE": mae,
            "RMSE": rmse,
            "NRMSE": nrmse,
            "R2": float(r2_score(y, p)) if len(y) >= 2 else float("nan"),
            "Pearson_r": pearson_r(y, p),
            "n_windows": int(len(df)),
        }
        rows.append(row)
        joint_rows.append(row)
    rows.append(
        {
            "joint": "mean",
            "MAE": float(np.mean([r["MAE"] for r in joint_rows])),
            "RMSE": float(np.mean([r["RMSE"] for r in joint_rows])),
            "NRMSE": float(np.nanmean([r["NRMSE"] for r in joint_rows])),
            "R2": float(np.nanmean([r["R2"] for r in joint_rows])),
            "Pearson_r": float(np.nanmean([r["Pearson_r"] for r in joint_rows])),
            "n_windows": int(len(df)),
        }
    )
    return pd.DataFrame(rows)


def per_activity_metrics(df: pd.DataFrame, min_windows: int = 10) -> pd.DataFrame:
    rows = []
    for activity, group in df.groupby("coarse_phase"):
        if len(group) < min_windows:
            for joint in JOINT_NAMES + ["mean"]:
                rows.append({"activity": activity, "joint": joint, "n_windows": len(group), "status": "insufficient test support"})
            continue
        m = torque_metrics(group)
        for _, row in m.iterrows():
            out = row.to_dict()
            out["activity"] = activity
            out["status"] = "ok"
            rows.append(out)
    return pd.DataFrame(rows)


def phase_metrics(true_ids: np.ndarray, pred_ids: np.ndarray, labels: list[str], out_dir: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    all_ids = list(range(len(labels)))
    supported_ids = sorted(int(x) for x in np.unique(true_ids) if 0 <= int(x) < len(labels))
    unsupported_ids = [i for i in all_ids if i not in supported_ids]
    rows = [
        {"metric": "accuracy", "value": float(accuracy_score(true_ids, pred_ids))},
        {"metric": "macro_precision_supported", "value": float(precision_score(true_ids, pred_ids, labels=supported_ids, average="macro", zero_division=0)) if supported_ids else float("nan")},
        {"metric": "macro_recall_supported", "value": float(recall_score(true_ids, pred_ids, labels=supported_ids, average="macro", zero_division=0)) if supported_ids else float("nan")},
        {"metric": "macro_f1_supported", "value": float(f1_score(true_ids, pred_ids, labels=supported_ids, average="macro", zero_division=0)) if supported_ids else float("nan")},
        {"metric": "macro_f1_all_predefined", "value": float(f1_score(true_ids, pred_ids, labels=all_ids, average="macro", zero_division=0))},
        {"metric": "weighted_f1", "value": float(f1_score(true_ids, pred_ids, average="weighted", zero_division=0))},
        {"metric": "supported_test_classes", "value": ",".join(labels[i] for i in supported_ids)},
        {"metric": "unsupported_test_classes", "value": ",".join(labels[i] for i in unsupported_ids)},
    ]
    cm = confusion_matrix(true_ids, pred_ids, labels=list(range(len(labels))))
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(out_dir / "phase_confusion_matrix.csv", encoding="utf-8-sig")
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels)), labels=labels, rotation=45, ha="right")
        ax.set_yticks(range(len(labels)), labels=labels)
        ax.set_xlabel("Predicted phase")
        ax.set_ylabel("True phase")
        ax.set_title("Coarse Phase Confusion Matrix")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(out_dir / "phase_confusion_matrix.png", dpi=300)
        plt.close(fig)
    except Exception:
        pass
    return pd.DataFrame(rows)
