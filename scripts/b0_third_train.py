"""Third B0: global-step diagnostics and AUPRC-selected training for LLPSense."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from sklearn.metrics import auc, average_precision_score, matthews_corrcoef, precision_recall_curve, roc_auc_score
from torch.nn.functional import binary_cross_entropy_with_logits

from b0_acceptance_split import apply_development_split
from b0_curve_replay import predict_logits
from b0_full_data import read_fold
from b0_full_train import load_features, make_components
from b0_second_train import B0Direct, prepare_conditions
from b0_train import original_observation_weights
from rebuild_bertig import sha
from training_runtime import (
    PreparedFold,
    configure_deterministic_runtime,
    device_info,
    load_verified_split,
    peak_memory_mib,
    reset_peak_memory,
)


def auprc_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(np.unique(y_true)) != 2:
        return float("nan")
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    return float(auc(recall, precision))


def point_losses(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return binary_cross_entropy_with_logits(
        torch.from_numpy(logits), torch.from_numpy(labels.astype(np.float32)), reduction="none"
    ).numpy()


def original_weighted_bce(rows: list[dict], losses: np.ndarray) -> float:
    if not rows:
        return float("nan")
    weights = np.array([row["original_observation_weight"] for row in rows])
    originals = len({row["original_id"] for row in rows})
    return float(np.sum(weights * losses) / originals)


def classification_at_threshold(labels: np.ndarray, probability: np.ndarray, threshold: float) -> dict:
    predicted = probability >= threshold
    positive = labels == 1
    negative = ~positive
    tp = int(np.sum(predicted & positive))
    tn = int(np.sum(~predicted & negative))
    fp = int(np.sum(predicted & negative))
    fn = int(np.sum(~predicted & positive))
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else float("nan")
    return {
        "mcc": float(matthews_corrcoef(labels, predicted)) if len(np.unique(labels)) == 2 else float("nan"),
        "accuracy": float(np.mean(predicted == positive)),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
    }


def metric_bundle(rows: list[dict], labels: np.ndarray, logits: np.ndarray, threshold: float = 0.5) -> dict:
    if not rows:
        return {}
    probability = torch.from_numpy(logits).sigmoid().numpy()
    losses = point_losses(logits, labels)
    both_classes = len(np.unique(labels)) == 2
    return {
        "rows": len(rows),
        "bce": float(np.mean(losses)),
        "original_weighted_bce": original_weighted_bce(rows, losses),
        "auprc": auprc_score(labels, probability),
        "auroc": float(roc_auc_score(labels, probability)) if both_classes else float("nan"),
        "ap": float(average_precision_score(labels, probability)) if both_classes else float("nan"),
        "brier": float(np.mean(np.square(probability - labels))),
        **classification_at_threshold(labels, probability, threshold),
    }


def evaluate_split(model: torch.nn.Module, inputs: list[torch.Tensor], rows: list[dict], prefix: str) -> tuple[dict, np.ndarray]:
    model.eval()
    logits = predict_logits(model, inputs)
    labels = np.array([row["label"] for row in rows])
    indices = {
        "true": np.array([i for i, row in enumerate(rows) if row["true_point"]]),
        "expanded": np.arange(len(rows)),
        "derived": np.array([i for i, row in enumerate(rows) if not row["true_point"]]),
    }
    metrics = {}
    for scope, selected in indices.items():
        if not len(selected):
            continue
        scoped_rows = [rows[int(i)] for i in selected]
        for name, value in metric_bundle(scoped_rows, labels[selected], logits[selected]).items():
            metrics[f"{prefix}_{scope}_{name}"] = value
    # Validation happens inside the batch loop; always restore Dropout for subsequent updates.
    model.train()
    return metrics, logits


def evaluate_checkpoint(model: torch.nn.Module, train_input: list[torch.Tensor], valid_input: list[torch.Tensor], tr: list[dict], va: list[dict]) -> dict:
    train_metrics, _ = evaluate_split(model, train_input, tr, "train")
    valid_metrics, _ = evaluate_split(model, valid_input, va, "validation")
    return {**train_metrics, **valid_metrics}


class EarlyStopper:
    def __init__(self, patience_checks: int, selection: str = "auprc") -> None:
        if selection not in ("auprc", "bce"):
            raise ValueError("selection must be 'auprc' or 'bce'")
        self.patience_checks = patience_checks
        self.selection = selection
        self.best_value = math.inf if selection == "bce" else -math.inf
        self.best_step = None
        self.best_state = None
        self.bad_checks = 0
        self.improved_last_check = False

    def update(self, step: int, current: float, model: torch.nn.Module) -> bool:
        self.improved_last_check = False
        if step == 0:
            return False  # Untrained diagnostics are never selected as a trained checkpoint.
        if not np.isfinite(current):
            raise ValueError("Undefined selection metric")
        improved = current < self.best_value if self.selection == "bce" else current > self.best_value
        if improved:
            self.best_value = current
            self.best_step = step
            self.best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
            self.bad_checks = 0
            self.improved_last_check = True
        else:
            self.bad_checks += 1
        return self.bad_checks >= self.patience_checks

    def restore(self, model: torch.nn.Module) -> None:
        if self.best_state is None:
            raise RuntimeError("No trained checkpoint was selected")
        model.load_state_dict(self.best_state)
        model.eval()


def choose_threshold(labels: np.ndarray, probability: np.ndarray) -> float:
    return float(max(
        np.unique(probability),
        key=lambda value: (matthews_corrcoef(labels, probability >= value), -abs(value - 0.5), -value),
    ))


def train(
    data: Path, source: str, outer_fold: int, features: Path, out: Path, seed: int,
    lr: float, dropout: float, weight_decay: float, batch_size: int,
    max_steps: int, eval_every_steps: int, patience_checks: int,
    development_split: Path | None = None, device: str = "cpu",
    require_acceptance_split: bool = False,
    development_cohort: Path | None = None, selection: str = "auprc",
    prepared_fold: PreparedFold | None = None,
) -> dict:
    start = time.monotonic()
    if development_cohort is not None and not require_acceptance_split:
        raise ValueError("--development-cohort requires --require-acceptance-split")
    configure_deterministic_runtime(device)
    torch.manual_seed(seed)
    reset_peak_memory(device)
    if prepared_fold is not None:
        if development_split is not None or development_cohort is not None or require_acceptance_split:
            raise ValueError("Choose one development fold protocol")
        originals, embeddings, audit = prepared_fold.originals, prepared_fold.embeddings, prepared_fold.audit
        tr, va = prepared_fold.train, prepared_fold.validation
        feature_summary, split_metadata = prepared_fold.feature_summary, prepared_fold.split_metadata
    else:
        original_rows, rows, audit = read_fold(data, source, outer_fold)
        originals = {row["id"]: row for row in original_rows}
        embeddings = load_features(features, source, outer_fold, audit)
        feature_summary = json.loads((features / "embedding_summary.json").read_text())
        used = {row["construct_id"] for row in rows}
        expected_hashes = {
            row["construct_id"]: sha(row["sequence"].encode())
            for row in original_rows if row["source"] == source and row["construct_id"] in used
        }
        if set(embeddings) != used or feature_summary["model_input_sha256"] != expected_hashes:
            raise ValueError("Construct-to-embedding mapping differs")
        if require_acceptance_split:
            if development_split is None:
                raise ValueError("--require-acceptance-split needs an explicit --development-split; "
                                 "the first-round comparison must not fall back to the old fold split")
            tr, va, split_metadata = load_verified_split(
                development_split, rows, audit, outer_fold, source, development_cohort,
            )
        elif development_split is None:
            tr = [row for row in rows if row["split_by_fold"][str(outer_fold)] == "train"]
            va = [row for row in rows if row["split_by_fold"][str(outer_fold)] == "validation"]
            split_metadata = {}
        else:
            mapping = json.loads(development_split.read_text())
            mapping["file_sha256"] = sha(development_split.read_bytes())
            tr, va, split_metadata = apply_development_split(rows, mapping, audit, outer_fold, source)
    true_va = [row for row in va if row["true_point"]]
    if not tr or not true_va or {row["label"] for row in tr} != {0, 1} or {row["label"] for row in true_va} != {0, 1}:
        raise ValueError("Development fold lacks class coverage")

    train_conditions, valid_conditions, scaling = prepare_conditions(source, tr, va)
    train_input = [train_conditions, *make_components(source, tr, originals, embeddings)]
    valid_input = [valid_conditions, *make_components(source, va, originals, embeddings)]
    # The full development tensors fit on the accelerator; move once, index per batch.
    train_input = [tensor.to(device) for tensor in train_input]
    valid_input = [tensor.to(device) for tensor in valid_input]
    y_tr = torch.tensor([row["label"] for row in tr], dtype=torch.float32, device=device)
    if source == "LLPSense":
        unique_ids = {
            original_id: i for i, original_id in enumerate(dict.fromkeys(row["original_id"] for row in tr))
        }
        parent = np.array([unique_ids[row["original_id"]] for row in tr])
        weights_np = original_observation_weights(parent)
        expected = np.array([row["original_observation_weight"] * len(tr) / len(unique_ids) for row in tr])
        if not np.allclose(weights_np, expected, atol=1e-12):
            raise ValueError("Original-observation weights are inconsistent")
    else:
        weights_np = np.ones(len(tr), dtype=np.float64)
    weights = torch.from_numpy(weights_np.astype(np.float32)).to(device)

    input_width = sum(array.shape[1] for array in train_input)
    model = B0Direct(input_width).to(device)
    model.head[2].p = dropout
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed)
    stopper = EarlyStopper(patience_checks, selection)
    selection_key = f"validation_true_{selection}"
    out.mkdir(parents=True, exist_ok=False)
    step, epoch, stop = 0, 1, False
    stop_reason = "max_steps"
    optimize_seconds = 0.0
    with (out / "batch_history.tsv").open("x", newline="") as batch_handle:
        batch_table = csv.writer(batch_handle, delimiter="\t")
        batch_table.writerow(("global_step", "epoch", "batch_size", "train_batch_weighted_bce"))
        eval_rows = []
        initial = evaluate_checkpoint(model, train_input, valid_input, tr, va)
        eval_rows.append({"global_step": 0, "epoch": 0, **initial})
        while step < max_steps and not stop:
            for index in torch.randperm(len(y_tr), generator=generator).split(batch_size):
                model.train()
                optimizer.zero_grad()
                optimize_start = time.monotonic()
                logits = model(*(array[index] for array in train_input))
                losses = binary_cross_entropy_with_logits(logits, y_tr[index], reduction="none")
                loss = (losses * weights[index]).mean()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training objective")
                loss.backward()
                optimizer.step()
                optimize_seconds += time.monotonic() - optimize_start
                step += 1
                batch_table.writerow((step, epoch, len(index), loss.item()))
                if step % eval_every_steps == 0 or step == max_steps:
                    batch_handle.flush()
                    metrics = evaluate_checkpoint(model, train_input, valid_input, tr, va)
                    eval_rows.append({"global_step": step, "epoch": epoch, **metrics})
                    stop = stopper.update(step, metrics[selection_key], model)
                    model.train()
                    if stop:
                        stop_reason = "patience_checks"
                if stop or step >= max_steps:
                    break
            if not stop and step < max_steps:
                epoch += 1
        fieldnames = list(eval_rows[0])
        with (out / "eval_history.tsv").open("x", newline="") as eval_handle:
            eval_table = csv.DictWriter(eval_handle, fieldnames=fieldnames, delimiter="\t")
            eval_table.writeheader()
            eval_table.writerows(eval_rows)

    stopper.restore(model)
    restored = evaluate_checkpoint(model, train_input, valid_input, tr, va)
    if not np.isclose(restored[selection_key], stopper.best_value, rtol=0, atol=1e-7):
        raise ValueError("Restored checkpoint differs from its recorded selection metric")
    _, valid_logits = evaluate_split(model, valid_input, va, "validation")
    valid_probability = torch.from_numpy(valid_logits).sigmoid().numpy()
    y_va = np.array([row["label"] for row in va])
    true_indices = np.array([i for i, row in enumerate(va) if row["true_point"]])
    threshold = choose_threshold(y_va[true_indices], valid_probability[true_indices])
    final_metrics = {}
    for scope, selected in {
        "true_points": true_indices,
        "all_expanded": np.arange(len(va)),
        "derived_only": np.array([i for i, row in enumerate(va) if not row["true_point"]]),
    }.items():
        if not len(selected):
            continue
        scoped_rows = [va[int(i)] for i in selected]
        final_metrics[scope] = metric_bundle(scoped_rows, y_va[selected], valid_logits[selected], threshold)
    with (out / "validation_predictions.tsv").open("x", newline="") as handle:
        table = csv.writer(handle, delimiter="\t")
        table.writerow(("expanded_id", "original_id", "group", "label", "true_point", "logit", "probability"))
        table.writerows(
            (row["id"], row["original_id"], row["group"], row["label"], int(row["true_point"]), float(logit), float(probability))
            for row, logit, probability in zip(va, valid_logits, valid_probability, strict=True)
        )
    np.savez(out / "b0_weights.npz", **{name: value.detach().cpu().numpy() for name, value in model.state_dict().items()})
    summary = {
        "scope": f"b0_third_global_step_{selection}",
        "source": source,
        "seed": seed,
        "outer_fold": outer_fold,
        "original_records_sha256": audit["original_records_sha256"],
        "model_inputs_sha256": audit["model_inputs_sha256"],
        "pooled_sha256": feature_summary["pooled_sha256"],
        "train_code_sha256": sha(Path(__file__).read_bytes()),
        **device_info(device),
        "peak_memory_mib": peak_memory_mib(device),
        "architecture": "B0Direct; no component projections; no missing-mask input",
        "input_width": input_width,
        "params": sum(parameter.numel() for parameter in model.parameters()),
        "lr": lr,
        "dropout": dropout,
        "weight_decay": weight_decay,
        "batch_size": batch_size,
        "max_steps": max_steps,
        "eval_every_steps": eval_every_steps,
        "patience_checks": patience_checks,
        "total_steps": step,
        "best_global_step": stopper.best_step,
        "selection": selection,
        "best_selection_value": stopper.best_value,
        "best_auprc": restored["validation_true_auprc"],
        "stop_reason": stop_reason,
        "optimize_seconds": round(optimize_seconds, 2),
        "avg_step_seconds": round(optimize_seconds / step, 6) if step else None,
        "original_train": len({row["original_id"] for row in tr}),
        "weighted_train_points": len(tr),
        "validation_true_points": len(true_va),
        "validation_all_expanded": len(va),
        "validation_groups": len({row["group"] for row in va}),
        "train_original_prevalence": float(np.mean([
            row["label"] for row in {row["original_id"]: row for row in tr}.values()
        ])),
        **split_metadata,
        "preprocessing": scaling,
        "restored_checkpoint_metrics": restored,
        "validation_metrics": final_metrics,
        "validation_mcc_threshold": threshold,
        "outer_holdout_scored": 0,
        "seconds": round(time.monotonic() - start, 2),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--source", choices=("LLPSense", "RNAPSEC"), required=True)
    parser.add_argument("--outer-fold", type=int, default=0)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--development-split", type=Path)
    parser.add_argument("--development-cohort", type=Path,
                        help="Audited subset of the accepted training and validation roles")
    parser.add_argument("--require-acceptance-split", action="store_true",
                        help="Enforce the accepted seed-2026 split fingerprint and statistics; "
                             "required for the unified first-round comparison runs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=6000)
    parser.add_argument("--eval-every-steps", type=int, default=100)
    parser.add_argument("--patience-checks", type=int, default=20)
    parser.add_argument("--selection", choices=("auprc", "bce"), default="auprc")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="CPU keeps the historical single-threaded behaviour; "
                             "the unified first-round comparison runs on CUDA")
    args = parser.parse_args()
    if args.lr <= 0 or args.weight_decay < 0 or not 0 <= args.dropout < 1:
        parser.error("Invalid optimizer or dropout setting")
    if min(args.batch_size, args.max_steps, args.eval_every_steps, args.patience_checks) < 1:
        parser.error("Step and batch settings must be positive")
    print(json.dumps(train(
        args.data, args.source, args.outer_fold, args.features, args.out, args.seed,
        args.lr, args.dropout, args.weight_decay, args.batch_size,
        args.max_steps, args.eval_every_steps, args.patience_checks,
        development_split=args.development_split, device=args.device,
        require_acceptance_split=args.require_acceptance_split,
        development_cohort=args.development_cohort, selection=args.selection,
    )))


if __name__ == "__main__":
    main()
