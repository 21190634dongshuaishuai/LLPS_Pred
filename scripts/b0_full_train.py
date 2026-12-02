"""Train and validate B0 on one complete-author-data outer development fold."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from torch.nn.functional import binary_cross_entropy_with_logits

from b0_data import AMINO_ACIDS
from b0_full_data import read_fold
from b0_train import B0, original_observation_weights, standardize_conditions
from rebuild_bertig import sha


def transformed_conditions(source: str, rows: list[dict]) -> np.ndarray:
    values = np.array([row["conditions"] for row in rows], dtype=np.float64)
    if source == "LLPSense":
        if values.shape[1] != 13:
            raise ValueError("LLPSense requires 13 author condition fields")
        values[:, [0, 3, 4, 5]] = np.log1p(values[:, [0, 3, 4, 5]])
    else:
        if values.shape[1] != 5:
            raise ValueError("RNAPSEC requires five author condition fields")
        # The two released concentrations are already log10(uM); only ionic strength is transformed.
        values[:, 4] = np.log1p(1000.0 * values[:, 4])
    return values


def load_features(path: Path, source: str, outer_fold: int, audit: dict) -> dict[str, np.ndarray]:
    summary = json.loads((path / "embedding_summary.json").read_text())
    pooled = path / "pooled.npz"
    if (
        summary["source"] != source
        or summary["outer_fold"] != outer_fold
        or summary["original_records_sha256"] != audit["original_records_sha256"]
        or summary["model_inputs_sha256"] != audit["model_inputs_sha256"]
        or summary["pooled_sha256"] != sha(pooled.read_bytes())
        or summary["outer_holdout_embedded"] != 0
    ):
        raise ValueError("Feature cache does not match the full-data development fold")
    with np.load(pooled, allow_pickle=False) as arrays:
        ids, vectors = arrays["construct_ids"], arrays["features"]
        if vectors.shape != (len(ids), 1024 + len(AMINO_ACIDS)) or not np.isfinite(vectors).all():
            raise ValueError("Invalid pooled ProtT5 feature array")
        return dict(zip(ids, vectors, strict=True))


def make_components(source: str, rows: list[dict], originals: dict[str, dict], embeddings: dict[str, np.ndarray]) -> list[torch.Tensor]:
    protein = np.stack([embeddings[row["construct_id"]] for row in rows])
    components = [torch.from_numpy(protein)]
    if source == "RNAPSEC":
        rna = np.array([originals[row["original_id"]]["rna_composition"] for row in rows], np.float32)
        components.append(torch.from_numpy(rna))
    return components


def predict(model: torch.nn.Module, inputs: list[torch.Tensor], batch_size: int = 4096) -> np.ndarray:
    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(inputs[0]), batch_size):
            index = slice(start, start + batch_size)
            predictions.append(model(*(array[index] for array in inputs)).sigmoid().numpy())
    return np.concatenate(predictions)


def scores(y: np.ndarray, probability: np.ndarray, training_prevalence: float, threshold: float) -> dict:
    if probability.shape != y.shape or not np.isfinite(probability).all():
        raise ValueError("Invalid prediction probabilities")
    both_classes = set(y.tolist()) == {0, 1}
    baseline = np.full(len(y), training_prevalence)
    return {
        "rows": len(y),
        "positive": int(y.sum()),
        "prevalence": float(y.mean()),
        "ap": float(average_precision_score(y, probability)) if both_classes else None,
        "auroc": float(roc_auc_score(y, probability)) if both_classes else None,
        "mcc": float(matthews_corrcoef(y, probability >= threshold)) if both_classes else None,
        "brier": float(np.mean(np.square(probability - y))),
        "training_prevalence_ap": float(average_precision_score(y, baseline)) if both_classes else None,
        "training_prevalence_brier": float(np.mean(np.square(baseline - y))),
    }


def train(data: Path, source: str, outer_fold: int, features: Path, out: Path, seed: int, max_epochs: int) -> dict:
    start = time.monotonic()
    # Single-threaded CPU math makes independent acceptance replays byte-identical.
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    original_rows, rows, audit = read_fold(data, source, outer_fold)
    originals = {row["id"]: row for row in original_rows}
    embeddings = load_features(features, source, outer_fold, audit)
    used_construct_ids = {row["construct_id"] for row in rows}
    expected_sequence_hashes = {
        row["construct_id"]: sha(row["sequence"].encode())
        for row in original_rows
        if row["source"] == source and row["construct_id"] in used_construct_ids
    }
    feature_summary = json.loads((features / "embedding_summary.json").read_text())
    if set(embeddings) != used_construct_ids or feature_summary["model_input_sha256"] != expected_sequence_hashes:
        raise ValueError("Construct-to-embedding mapping differs from the audited sequences")
    tr = [row for row in rows if row["split_by_fold"][str(outer_fold)] == "train"]
    va = [row for row in rows if row["split_by_fold"][str(outer_fold)] == "validation"]
    true_va = [row for row in va if row["true_point"]]
    if not tr or not true_va or {row["label"] for row in tr} != {0, 1} or {row["label"] for row in true_va} != {0, 1}:
        raise ValueError("The full-data development fold lacks required class coverage")

    x_tr = transformed_conditions(source, tr)
    x_va = transformed_conditions(source, va)
    x_train, x_valid, scaling = standardize_conditions(x_tr, x_va)
    train_input = [torch.from_numpy(x_train), *make_components(source, tr, originals, embeddings)]
    validation_input = [torch.from_numpy(x_valid), *make_components(source, va, originals, embeddings)]
    y_tr = torch.tensor([row["label"] for row in tr], dtype=torch.float32)
    y_va = np.array([row["label"] for row in va])
    true_indices = np.array([i for i, row in enumerate(va) if row["true_point"]])
    y_true = y_va[true_indices]

    if source == "LLPSense":
        unique_ids = {
            original_id: i
            for i, original_id in enumerate(dict.fromkeys(row["original_id"] for row in tr))
        }
        parent = np.array([unique_ids[row["original_id"]] for row in tr])
        weights_np = original_observation_weights(parent)
        expected = np.array([
            row["original_observation_weight"] * len(tr) / len(unique_ids) for row in tr
        ])
        if not np.allclose(weights_np, expected, atol=1e-12):
            raise ValueError("Expanded-point weights do not implement original-observation-equal BCE")
    else:
        weights_np = np.ones(len(tr), dtype=np.float64)
    weights = torch.from_numpy(weights_np.astype(np.float32))

    model = B0(tuple(array.shape[1] for array in train_input[1:]), x_train.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)
    out.mkdir(parents=True, exist_ok=False)
    best_ap, best_epoch, best_state = -math.inf, 0, {}
    batch_size, patience = 64, 10
    with (out / "history.tsv").open("x", newline="") as handle:
        table = csv.writer(handle, delimiter="\t")
        table.writerow(("epoch", "train_weighted_bce", "validation_true_point_ap", "validation_all_expanded_ap"))
        for epoch in range(1, max_epochs + 1):
            model.train()
            train_loss = 0.0
            for index in torch.randperm(len(y_tr), generator=generator).split(batch_size):
                optimizer.zero_grad()
                logits = model(*(array[index] for array in train_input))
                point_losses = binary_cross_entropy_with_logits(logits, y_tr[index], reduction="none")
                loss = (point_losses * weights[index]).mean()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training objective")
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(index)
            probability = predict(model, validation_input)
            true_ap = float(average_precision_score(y_true, probability[true_indices]))
            expanded_ap = float(average_precision_score(y_va, probability)) if len(set(y_va.tolist())) == 2 else math.nan
            if true_ap > best_ap:
                best_ap, best_epoch = true_ap, epoch
                best_state = {name: value.clone() for name, value in model.state_dict().items()}
            table.writerow((epoch, train_loss / len(y_tr), true_ap, expanded_ap))
            handle.flush()
            if epoch == 1 or epoch % 10 == 0:
                print(f"{source} epoch {epoch}/{max_epochs}, validation true-point AP {true_ap:.6f}", flush=True)
            if epoch - best_epoch >= patience:
                break

    model.load_state_dict(best_state)
    pred = predict(model, validation_input)
    true_pred = pred[true_indices]
    threshold = max(
        np.unique(true_pred),
        key=lambda value: (matthews_corrcoef(y_true, true_pred >= value), -abs(value - 0.5)),
    )
    training_prevalence = float(y_tr.mean())
    metrics = {
        "true_points": scores(y_true, true_pred, training_prevalence, threshold),
        "all_expanded": scores(y_va, pred, training_prevalence, threshold),
    }
    prediction_path = out / "validation_predictions.tsv"
    with prediction_path.open("x", newline="") as handle:
        table = csv.writer(handle, delimiter="\t")
        table.writerow(("expanded_id", "original_id", "group", "label", "probability", "true_point"))
        table.writerows(
            (row["id"], row["original_id"], row["group"], row["label"], float(probability), int(row["true_point"]))
            for row, probability in zip(va, pred, strict=True)
        )
    np.savez(out / "b0_weights.npz", **{key: value.numpy() for key, value in best_state.items()})
    summary = {
        "scope": "complete_author_binary_b0_engineering_one_fold_one_seed",
        "source": source,
        "seed": seed,
        "outer_fold": outer_fold,
        "original_records_sha256": audit["original_records_sha256"],
        "model_inputs_sha256": audit["model_inputs_sha256"],
        "pooled_sha256": json.loads((features / "embedding_summary.json").read_text())["pooled_sha256"],
        "train_code_sha256": sha(Path(__file__).read_bytes()),
        "torch": str(torch.__version__),
        "original_train": len({row["original_id"] for row in tr}),
        "weighted_train_points": len(tr),
        "validation_true_points": len(true_va),
        "validation_all_expanded": len(va),
        "validation_groups": len({row["group"] for row in va}),
        "preprocessing": scaling,
        "optimizer": "AdamW",
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "batch_size": batch_size,
        "dropout": 0.1,
        "loss": "BCEWithLogitsLoss; original-observation-equal" if source == "LLPSense" else "BCEWithLogitsLoss; record-equal",
        "early_stopping": "validation true-point AP; patience 10; restore best checkpoint",
        "epochs": epoch,
        "best_epoch": best_epoch,
        "params": sum(parameter.numel() for parameter in model.parameters()),
        "metrics": metrics,
        "validation_mcc_threshold": float(threshold),
        "outer_holdout_scored": 0,
        "validation_predictions_sha256": sha(prediction_path.read_bytes()),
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
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=100)
    args = parser.parse_args()
    if args.max_epochs < 1:
        parser.error("--max-epochs must be positive")
    print(json.dumps(train(args.data, args.source, args.outer_fold, args.features, args.out, args.seed, args.max_epochs)))


if __name__ == "__main__":
    main()
