from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run(cmd: list[str]) -> None:
    print("RUN", " ".join(str(x) for x in cmd))
    subprocess.run(cmd, check=True, cwd=ROOT.parent)


def train_cmd(py: str, model: str, horizon: int = 100, feature_set: str = "emg_causal_phase", quick: bool = False, seed: int = 2026) -> list[str]:
    cmd = [
        py,
        str(ROOT / "train.py"),
        "--model",
        model,
        "--horizon-ms",
        str(horizon),
        "--feature-set",
        feature_set,
        "--seed",
        str(seed),
    ]
    if quick:
        cmd.append("--quick")
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SCI evaluation workflow.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    quick = args.quick or not args.full
    py = sys.executable

    run([py, str(ROOT / "audit_dataset.py")])
    run([py, str(ROOT / "splits.py")])
    run([py, str(ROOT / "validate_causal_contact.py")])
    for h in [0, 50, 100, 150, 200]:
        run([py, str(ROOT / "validate_no_leakage.py"), "--horizon-ms", str(h), "--feature-set", "emg_causal_phase"])

    input_sets = [
        "raw_emg",
        "engineered_emg",
        "contact_only",
        "causal_phase_only",
        "emg_contact",
        "emg_causal_phase",
        "oracle_phase_only",
        "emg_oracle_phase",
    ]
    baselines = ["ridge", "mlp", "lstm", "gru", "tcn", "transformer", "proposed_tcn"]
    horizons = [0, 50, 100, 150, 200]

    run(train_cmd(py, "proposed_tcn", 100, "emg_causal_phase", quick))
    for feature_set in input_sets:
        run(train_cmd(py, "proposed_tcn", 100, feature_set, quick))
    for model in baselines:
        run(train_cmd(py, model, 100, "emg_causal_phase", quick))
    for horizon in horizons:
        run(train_cmd(py, "proposed_tcn", horizon, "emg_causal_phase", quick))

    if quick:
        run([py, str(ROOT / "run_seed_stability.py"), "--quick", "--seeds", "2024", "2025"])
        run([py, str(ROOT / "bootstrap_ci.py"), "--repetitions", "50"])
    else:
        run([py, str(ROOT / "run_seed_stability.py")])
        run([py, str(ROOT / "bootstrap_ci.py"), "--repetitions", "1000"])
    run([py, str(ROOT / "torque_magnitude_analysis.py")])
    eff_cmd = [py, str(ROOT / "compute_model_efficiency.py")]
    if quick:
        eff_cmd.append("--quick")
    run(eff_cmd)
    run([py, str(ROOT / "aggregate_results.py")])
    run([py, str(ROOT / "generate_sci_summary.py")])


if __name__ == "__main__":
    main()
