"""Verify the seed-2026 B0 acceptance and paired author-baseline results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_tsv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def constant_metrics(labels: np.ndarray, probability: float) -> dict:
    labels = labels.astype(np.float64)
    return {
        "probability": float(probability),
        "bce": float(-np.mean(labels * np.log(probability) + (1 - labels) * np.log(1 - probability))),
        "brier": float(np.mean((probability - labels) ** 2)),
    }


def verify_b0(run: Path, split_path: Path) -> tuple[dict, list[dict]]:
    summary = json.loads((run / "summary.json").read_text())
    split = json.loads(split_path.read_text())
    history = read_tsv(run / "eval_history.tsv")
    batches = read_tsv(run / "batch_history.tsv")
    predictions = read_tsv(run / "validation_predictions.tsv")
    assert summary["development_split_sha256"] == sha(split_path)
    assert summary["outer_holdout_scored"] == 0
    assert len(history) == 21 and int(history[0]["global_step"]) == 0
    assert len(batches) == summary["total_steps"] == 2000
    assert summary["best_global_step"] < summary["max_steps"]
    assert len(predictions) == summary["validation_all_expanded"]
    trained = [row for row in history if int(row["global_step"]) > 0]
    best = max(trained, key=lambda row: float(row["validation_true_auprc"]))
    assert int(best["global_step"]) == summary["best_global_step"]
    assert np.isclose(float(best["validation_true_auprc"]), summary["validation_metrics"]["true_points"]["auprc"])
    initial = history[0]
    learning = {
        "initial_train_true_bce": float(initial["train_true_bce"]),
        "minimum_train_true_bce": min(float(row["train_true_bce"]) for row in trained),
        "initial_validation_true_bce": float(initial["validation_true_bce"]),
        "minimum_validation_true_bce": min(float(row["validation_true_bce"]) for row in trained),
        "initial_validation_true_auprc": float(initial["validation_true_auprc"]),
        "best_validation_true_auprc": float(best["validation_true_auprc"]),
    }
    assert learning["minimum_train_true_bce"] < learning["initial_train_true_bce"]
    assert learning["minimum_validation_true_bce"] < learning["initial_validation_true_bce"]
    assert learning["best_validation_true_auprc"] > learning["initial_validation_true_auprc"]
    true_predictions = [row for row in predictions if row["true_point"] == "1"]
    labels = np.asarray([int(row["label"]) for row in true_predictions])
    metrics = summary["validation_metrics"]["true_points"]
    prevalence = float(labels.mean())
    constant = constant_metrics(labels, summary["train_original_prevalence"])
    assert metrics["auprc"] > prevalence and metrics["auroc"] > 0.5
    assert summary["development_split_seed"] == split["seed"] == 2026
    result = {
        "status": "passed",
        "scope": "LLPSense B0 seed2026 development acceptance only",
        "best_global_step": summary["best_global_step"],
        "stop_reason": summary["stop_reason"],
        "train_original_with_input": summary["original_train"],
        "train_expanded": summary["weighted_train_points"],
        "validation_original": split["counts"]["validation"]["original_rows"],
        "validation_true_points": summary["validation_true_points"],
        "validation_all_expanded": summary["validation_all_expanded"],
        "validation_groups": summary["validation_groups"],
        "validation_prevalence": prevalence,
        "train_original_prevalence": summary["train_original_prevalence"],
        "constant_reference": constant,
        "bce_below_constant": metrics["bce"] < constant["bce"],
        "brier_below_constant": metrics["brier"] < constant["brier"],
        "learning": learning,
        "metrics": summary["validation_metrics"],
        "validation_mcc_threshold": summary["validation_mcc_threshold"],
        "hashes": {
            "split": sha(split_path), "batch_history": sha(run / "batch_history.tsv"),
            "eval_history": sha(run / "eval_history.tsv"),
            "validation_predictions": sha(run / "validation_predictions.tsv"),
            "weights": sha(run / "b0_weights.npz"),
        },
        "notes": [
            "Best AUPRC checkpoint is within the 2000-step cap and is restored instead of final-step weights.",
            "AUPRC exceeds the validation prevalence and AUROC exceeds 0.5; no old-validation score threshold is imposed.",
            "This is not an outer-test evaluation or evidence of independent-family generalization.",
            "Probability error relative to the constant reference is reported, not hidden or used as a new post-hoc rejection rule.",
        ],
        "outer_holdout_scored": 0,
    }
    return result, history


def paired_llpsense(b0_run: Path, author_run: Path) -> dict:
    b0_summary = json.loads((b0_run / "summary.json").read_text())
    author_summary = json.loads((author_run / "summary.json").read_text())
    b0 = [row for row in read_tsv(b0_run / "validation_predictions.tsv") if row["true_point"] == "1"]
    author = [row for row in read_tsv(author_run / "validation_predictions.tsv") if row["true_point"] == "1"]
    key = lambda row: (row["original_id"], row["group"], row["label"])
    assert len(b0) == len(author) == 180
    assert [key(row) for row in b0] == [key(row) for row in author]
    b0_metrics = b0_summary["validation_metrics"]["true_points"]
    author_metrics = author_summary["metrics"]["validation_true_points"]
    names = ("auprc", "auroc", "ap", "mcc", "accuracy", "f1", "precision", "recall", "specificity", "bce", "brier")
    return {
        "evaluation_rows": 180,
        "ids_labels_groups_identical": True,
        "metrics": {
            name: {
                "b0": b0_metrics[name], "author_llpsense": author_metrics[name],
                "delta_b0_minus_author": b0_metrics[name] - author_metrics[name],
            } for name in names
        },
    }


def plot_history(history: list[dict], best_step: int, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = np.asarray([int(row["global_step"]) for row in history])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    axes[0].plot(steps, [float(row["train_true_bce"]) for row in history], label="Train true-point BCE")
    axes[0].plot(steps, [float(row["validation_true_bce"]) for row in history], label="Validation true-point BCE")
    axes[0].axvline(best_step, color="black", linestyle="--", linewidth=1, label="Best AUPRC step")
    axes[0].set(xlabel="Global step", ylabel="BCE", title="Optimization and validation loss")
    axes[1].plot(steps, [float(row["validation_true_auprc"]) for row in history], color="darkred", label="Validation true-point AUPRC")
    axes[1].axvline(best_step, color="black", linestyle="--", linewidth=1, label="Best checkpoint")
    axes[1].set(xlabel="Global step", ylabel="AUPRC", title="Checkpoint selection")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.run
    b0_run = root / "dev2026_seed42"
    verification, history = verify_b0(b0_run, root / "development_split_seed2026.json")
    author_llpsense = root / "author_llpsense" / "summary.json"
    author_rnapsec = root / "author_rnapsec" / "summary.json"
    paired = None
    if author_llpsense.exists():
        paired = paired_llpsense(b0_run, root / "author_llpsense")
        verification["paired_llpsense"] = paired
    if author_rnapsec.exists():
        rnapsec = json.loads(author_rnapsec.read_text())
        assert rnapsec["outer_holdout_scored"] == 0 and rnapsec["inner_candidates"] == 35
        verification["author_rnapsec"] = rnapsec
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    if paired is not None:
        (args.out / "paired_llpsense_metrics.json").write_text(json.dumps(paired, indent=2) + "\n")
    plot_history(history, verification["best_global_step"], args.out / "dev2026_training_curve.png")
    print(json.dumps({
        "status": verification["status"], "best_step": verification["best_global_step"],
        "auprc": verification["metrics"]["true_points"]["auprc"],
        "auroc": verification["metrics"]["true_points"]["auroc"],
        "llpsense_paired": paired is not None, "rnapsec_included": author_rnapsec.exists(),
    }))


if __name__ == "__main__":
    main()
