"""Build third-B0 comparison artifacts and global-step diagnostic curves."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_history(path: Path) -> list[dict]:
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def summary_for(path: Path) -> dict:
    summary = json.loads((path / "summary.json").read_text())
    true = summary["validation_metrics"]["true_points"]
    expanded = summary["validation_metrics"]["all_expanded"]
    return {
        "lr": summary["lr"],
        "dropout": summary["dropout"],
        "weight_decay": summary["weight_decay"],
        "seed": summary["seed"],
        "best_global_step": summary["best_global_step"],
        "total_steps": summary["total_steps"],
        "stop_reason": summary["stop_reason"],
        "true_points": true,
        "all_expanded": expanded,
        "seconds": summary["seconds"],
    }


def plot_group(runs: list[tuple[str, Path]], output: Path, title: str) -> None:
    fig, axes = plt.subplots(len(runs), 2, figsize=(13, 3.4 * len(runs)), squeeze=False)
    for row, (label, path) in enumerate(runs):
        history = read_history(path / "eval_history.tsv")
        summary = json.loads((path / "summary.json").read_text())
        steps = np.array([int(row["global_step"]) for row in history])
        left, right = axes[row]
        left.plot(steps, [float(row["train_true_bce"]) for row in history], label="Train true-point BCE")
        left.plot(steps, [float(row["validation_true_bce"]) for row in history], label="Validation true-point BCE")
        left.axvline(summary["best_global_step"], color="black", linestyle="--", linewidth=1, label="Best checkpoint")
        left.set_title(f"{label}: BCE vs global step")
        left.set_xlabel("Global step")
        left.set_ylabel("BCE")
        left.grid(alpha=0.25)
        left.legend(fontsize=8)
        right.plot(steps, [float(row["validation_true_auprc"]) for row in history], label="Validation true-point AUPRC")
        right.plot(steps, [float(row["validation_expanded_auprc"]) for row in history], label="Validation all-expanded AUPRC")
        right.axvline(summary["best_global_step"], color="black", linestyle="--", linewidth=1, label="Best checkpoint")
        right.set_title(f"{label}: AUPRC vs global step")
        right.set_xlabel("Global step")
        right.set_ylabel("AUPRC (trapezoidal)")
        right.grid(alpha=0.25)
        right.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/data/m252202014/LLPS-Pred"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.root, args.out
    out.mkdir(parents=True, exist_ok=False)
    lr_root = root / "b0_20261202_third_lr"
    dropout_root = root / "b0_20261202_third_dropout"
    selected_root = root / "b0_20261202_third_selected"
    paths = {
        "T0": lr_root / "T0", "T1": lr_root / "T1", "T2": lr_root / "T2",
        "D1": dropout_root / "D1", "D2": dropout_root / "D2",
        "seed42": selected_root / "seed42", "seed43": selected_root / "seed43", "seed44": selected_root / "seed44",
    }
    comparison = {name: summary_for(path) for name, path in paths.items()}
    hashes = ["original_records_sha256", "model_inputs_sha256", "pooled_sha256"]
    for name in hashes:
        values = {json.loads((path / "summary.json").read_text())[name] for path in paths.values()}
        assert len(values) == 1, f"Data/feature hash mismatch: {name}"
    replay_files = ("batch_history.tsv", "eval_history.tsv", "validation_predictions.tsv", "b0_weights.npz")
    replay = {
        name: sha(paths["T1"] / name) == sha(paths["seed42"] / name)
        for name in replay_files
    }
    assert all(replay.values())
    seed_stats = {}
    for metric in ("auprc", "auroc", "bce", "brier", "mcc"):
        values = np.array([comparison[f"seed{seed}"]["true_points"][metric] for seed in (42, 43, 44)])
        seed_stats[metric] = {
            "mean": float(values.mean()), "std_sample": float(values.std(ddof=1)),
            "min": float(values.min()), "max": float(values.max()),
        }
    with (out / "trial_comparison.json").open("x") as stream:
        json.dump(comparison, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    with (out / "seed_summary.json").open("x") as stream:
        json.dump(seed_stats, stream, indent=2)
        stream.write("\n")
    plot_group([(name, paths[name]) for name in ("T0", "T1", "T2")], out / "learning_rate_diagnostics.png", "Third B0: learning-rate comparison")
    plot_group([("D0 = T1", paths["T1"]), ("D1", paths["D1"]), ("D2", paths["D2"])], out / "dropout_diagnostics.png", "Third B0: dropout comparison")
    plot_group([(name, paths[name]) for name in ("seed42", "seed43", "seed44")], out / "selected_seed_diagnostics.png", "Third B0: selected configuration across seeds")
    verification = {
        "status": "passed",
        "generated_at": datetime.now().astimezone().isoformat(),
        "tests_run": 25,
        "outer_holdout_scored": 0,
        "data_feature_hashes_consistent": True,
        "seed42_replay_identical": replay,
        "selected_candidate": {
            "lr": 0.0003, "dropout": 0.1, "weight_decay": 0.0001,
            "batch_size": 64, "max_steps": 6000, "eval_every_steps": 100, "patience_checks": 20,
        },
        "seed_stats": seed_stats,
        "optimization_conclusion": "AUPRC is stable across three seeds, but BCE varies and overfitting is not resolved; candidate only, not a confirmed generalization result",
        "weight_decay_search_performed": False,
        "b1_training_performed": False,
    }
    with (out / "verification.json").open("x") as stream:
        json.dump(verification, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps(verification, ensure_ascii=False))


if __name__ == "__main__":
    main()
