from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from sci_common import FIGURES_DIR, RESULTS_DIR, TABLES_DIR, ensure_dirs


def run_configs() -> pd.DataFrame:
    rows = []
    for path in RESULTS_DIR.iterdir():
        cfg_path = path / "config.json"
        if not cfg_path.exists():
            continue
        payload = json.loads(cfg_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "run_dir": path.name,
                "model": payload.get("model"),
                "horizon_ms": payload.get("horizon_ms"),
                "feature_set": payload.get("feature_set"),
                "seed": payload.get("seed"),
            }
        )
    return pd.DataFrame(rows)


def collect_csv(configs: pd.DataFrame, filename: str) -> pd.DataFrame:
    rows = []
    for _, cfg in configs.iterrows():
        path = RESULTS_DIR / cfg["run_dir"] / filename
        if not path.exists():
            continue
        df = pd.read_csv(path, encoding="utf-8-sig")
        for col in ["run_dir", "model", "horizon_ms", "feature_set", "seed"]:
            if col not in df.columns:
                df.insert(0, col, cfg[col])
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def plot_bar(df: pd.DataFrame, key: str, metric: str, out_name: str, title: str) -> None:
    import matplotlib.pyplot as plt

    data = df[df["joint"] == "mean"].copy()
    if data.empty:
        return
    data = data.sort_values(metric)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.bar(data[key].astype(str), data[metric])
    ax.set_xlabel(key.replace("_", " "))
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / out_name, dpi=300)
    plt.close(fig)


def plot_horizon(df: pd.DataFrame, metric: str, out_name: str) -> None:
    import matplotlib.pyplot as plt

    data = df[df["joint"] != "mean"].copy()
    mean = df[df["joint"] == "mean"].copy()
    if data.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for joint, group in data.groupby("joint"):
        group = group.sort_values("horizon_ms")
        ax.plot(group["horizon_ms"], group[metric], marker="o", label=joint.replace("_", " "))
    if not mean.empty:
        mean = mean.sort_values("horizon_ms")
        ax.plot(mean["horizon_ms"], mean[metric], marker="s", linewidth=2.5, color="black", label="mean")
    ax.set_xlabel("Prediction horizon (ms)")
    ax.set_ylabel(metric)
    ax.set_title(f"Prediction Horizon vs {metric}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / out_name, dpi=300)
    plt.close(fig)


def plot_per_activity_heatmap(df: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    data = df[(df["joint"] != "mean") & (df.get("status", "ok") == "ok")].copy()
    if data.empty:
        return
    pivot = data.pivot_table(index="activity", columns="joint", values="MAE", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    im = ax.imshow(pivot.to_numpy(float), cmap="viridis")
    ax.set_xticks(range(len(pivot.columns)), labels=[c.replace("_", " ") for c in pivot.columns], rotation=30, ha="right")
    ax.set_yticks(range(len(pivot.index)), labels=pivot.index)
    ax.set_title("Per-Activity Joint MAE")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "per_activity_joint_mae_heatmap.png", dpi=300)
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    configs = run_configs()
    if configs.empty:
        raise RuntimeError("No result directories with config.json found.")
    all_metrics = collect_csv(configs, "test_torque_metrics.csv")
    all_metrics.to_csv(RESULTS_DIR / "all_test_torque_metrics.csv", index=False, encoding="utf-8-sig")

    main_seed = 2026
    ablation_order = [
        "raw_emg",
        "engineered_emg",
        "contact_only",
        "causal_phase_only",
        "emg_contact",
        "emg_causal_phase",
        "oracle_phase_only",
        "emg_oracle_phase",
    ]
    baseline_order = ["ridge", "mlp", "lstm", "gru", "tcn", "transformer", "proposed_tcn"]
    horizon = all_metrics[
        (all_metrics["model"] == "proposed_tcn")
        & (all_metrics["feature_set"] == "emg_causal_phase")
        & (all_metrics["seed"] == main_seed)
    ].copy()
    horizon.to_csv(RESULTS_DIR / "horizon_results.csv", index=False, encoding="utf-8-sig")
    baseline = all_metrics[
        (all_metrics["horizon_ms"] == 100)
        & (all_metrics["feature_set"] == "emg_causal_phase")
        & (all_metrics["seed"] == main_seed)
        & (all_metrics["model"].isin(baseline_order))
    ].copy()
    baseline.to_csv(RESULTS_DIR / "baseline_model_results.csv", index=False, encoding="utf-8-sig")
    ablation = all_metrics[
        (all_metrics["model"] == "proposed_tcn")
        & (all_metrics["horizon_ms"] == 100)
        & (all_metrics["seed"] == main_seed)
        & (all_metrics["feature_set"].isin(ablation_order))
    ].copy()
    ablation.to_csv(RESULTS_DIR / "input_ablation_results.csv", index=False, encoding="utf-8-sig")
    per_activity = collect_csv(configs, "per_activity_torque_metrics.csv")
    per_activity = per_activity[
        (per_activity["model"] == "proposed_tcn")
        & (per_activity["horizon_ms"] == 100)
        & (per_activity["feature_set"] == "emg_causal_phase")
        & (per_activity["seed"] == main_seed)
    ].copy()
    per_activity.to_csv(RESULTS_DIR / "per_activity_results.csv", index=False, encoding="utf-8-sig")
    efficiency = collect_csv(configs, "model_efficiency.csv")
    efficiency.to_csv(RESULTS_DIR / "model_efficiency.csv", index=False, encoding="utf-8-sig")

    if not horizon.empty:
        plot_horizon(horizon, "MAE", "prediction_horizon_vs_mae.png")
        plot_horizon(horizon, "R2", "prediction_horizon_vs_r2.png")
    if not ablation.empty:
        plot_bar(ablation, "feature_set", "MAE", "input_ablation_mae.png", "Input Ablation MAE at 100 ms")
    if not baseline.empty:
        plot_bar(baseline, "model", "MAE", "baseline_comparison.png", "Baseline Model Comparison at 100 ms")
    if not per_activity.empty:
        plot_per_activity_heatmap(per_activity)

    audit = pd.read_csv(RESULTS_DIR / "phase_episode_summary.csv", encoding="utf-8-sig") if (RESULTS_DIR / "phase_episode_summary.csv").exists() else pd.DataFrame()
    ci = pd.read_csv(RESULTS_DIR / "bootstrap_confidence_intervals.csv", encoding="utf-8-sig") if (RESULTS_DIR / "bootstrap_confidence_intervals.csv").exists() else pd.DataFrame()
    seeds = pd.read_csv(RESULTS_DIR / "seed_stability_results.csv", encoding="utf-8-sig") if (RESULTS_DIR / "seed_stability_results.csv").exists() else pd.DataFrame()
    magnitude = pd.read_csv(RESULTS_DIR / "torque_magnitude_error_analysis.csv", encoding="utf-8-sig") if (RESULTS_DIR / "torque_magnitude_error_analysis.csv").exists() else pd.DataFrame()

    md = ["# Paper Tables (auto-generated)", ""]
    tables = [
        ("Table 1. Dataset and activity composition", audit),
        ("Table 2. Baseline model comparison at 100 ms", baseline[baseline["joint"] == "mean"] if not baseline.empty else baseline),
        ("Table 3. Proposed per-joint performance at 100 ms", horizon[(horizon["horizon_ms"] == 100) & (horizon["joint"] != "mean")] if not horizon.empty else horizon),
        ("Table 4. Input ablation", ablation[ablation["joint"] == "mean"] if not ablation.empty else ablation),
        ("Table 5. Prediction horizon", horizon[horizon["joint"] == "mean"] if not horizon.empty else horizon),
        ("Table 6. Per-activity analysis", per_activity[per_activity["joint"] == "mean"] if not per_activity.empty else per_activity),
        ("Table 7. 95% CI / seed stability", pd.concat([ci.assign(source="bootstrap_ci"), seeds.assign(source="seed_stability")], ignore_index=True) if (not ci.empty or not seeds.empty) else pd.DataFrame()),
    ]
    for title, df in tables:
        md.extend([f"## {title}", ""])
        md.append(df.head(80).to_markdown(index=False) if not df.empty else "_Not generated yet._")
        md.append("")
    (TABLES_DIR / "paper_tables.md").write_text("\n".join(md), encoding="utf-8")
    try:
        with pd.ExcelWriter(TABLES_DIR / "paper_tables.xlsx") as writer:
            for sheet, df in [
                ("dataset", audit),
                ("baseline", baseline),
                ("per_joint_100ms", horizon[horizon["horizon_ms"] == 100] if not horizon.empty else horizon),
                ("input_ablation", ablation),
                ("horizon", horizon),
                ("per_activity", per_activity),
                ("ci", ci),
                ("seed_stability", seeds),
                ("magnitude_error", magnitude),
                ("efficiency", efficiency),
            ]:
                df.to_excel(writer, sheet_name=sheet[:31], index=False)
    except Exception:
        pass
    print(f"Saved aggregate results under: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
