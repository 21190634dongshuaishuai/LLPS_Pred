"""Replay an accepted B0 run while adding per-epoch validation BCE logs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, matthews_corrcoef
from torch.nn.functional import binary_cross_entropy_with_logits

from b0_full_data import read_fold
from b0_full_train import load_features, make_components, transformed_conditions
from b0_second_train import B0Direct, prepare_conditions
from b0_train import B0, original_observation_weights, standardize_conditions
from rebuild_bertig import sha


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def predict_logits(model: torch.nn.Module, inputs: list[torch.Tensor], batch_size: int = 4096) -> np.ndarray:
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(inputs[0]), batch_size):
            index = slice(start, start + batch_size)
            # .cpu() keeps CPU behaviour unchanged and transfers CUDA logits correctly.
            values.append(model(*(array[index] for array in inputs)).cpu().numpy())
    return np.concatenate(values)


def bce_from_logits(logits: np.ndarray, labels: np.ndarray) -> float:
    return float(binary_cross_entropy_with_logits(
        torch.from_numpy(logits), torch.from_numpy(labels.astype(np.float32)), reduction="mean"
    ).item())


def replay(experiment: str, source: str, data: Path, features: Path, accepted: Path, out: Path) -> dict:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    original_rows, rows, audit = read_fold(data, source, 0)
    originals = {row["id"]: row for row in original_rows}
    embeddings = load_features(features, source, 0, audit)
    tr = [row for row in rows if row["split_by_fold"]["0"] == "train"]
    va = [row for row in rows if row["split_by_fold"]["0"] == "validation"]
    true_indices = np.array([i for i, row in enumerate(va) if row["true_point"]])
    y_tr = torch.tensor([row["label"] for row in tr], dtype=torch.float32)
    y_va = np.array([row["label"] for row in va])
    y_true = y_va[true_indices]

    if experiment == "first":
        raw_train = transformed_conditions(source, tr)
        raw_valid = transformed_conditions(source, va)
        x_train, x_valid, _ = standardize_conditions(raw_train, raw_valid)
        train_conditions = torch.from_numpy(x_train)
        valid_conditions = torch.from_numpy(x_valid)
    else:
        train_conditions, valid_conditions, _ = prepare_conditions(source, tr, va)
    train_input = [train_conditions, *make_components(source, tr, originals, embeddings)]
    valid_input = [valid_conditions, *make_components(source, va, originals, embeddings)]

    if source == "LLPSense":
        unique_ids = {
            original_id: i
            for i, original_id in enumerate(dict.fromkeys(row["original_id"] for row in tr))
        }
        parent = np.array([unique_ids[row["original_id"]] for row in tr])
        weights_np = original_observation_weights(parent)
    else:
        weights_np = np.ones(len(tr), dtype=np.float64)
    weights = torch.from_numpy(weights_np.astype(np.float32))

    if experiment == "first":
        model = B0(tuple(array.shape[1] for array in train_input[1:]), train_conditions.shape[1])
    else:
        model = B0Direct(sum(array.shape[1] for array in train_input))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(42)
    out.mkdir(parents=True, exist_ok=False)
    best_ap, best_epoch, best_state = -math.inf, 0, {}
    with (out / "history.tsv").open("x", newline="") as handle:
        table = csv.writer(handle, delimiter="\t")
        table.writerow((
            "epoch", "train_weighted_bce", "validation_true_point_bce",
            "validation_all_expanded_bce", "validation_true_point_ap", "validation_all_expanded_ap",
        ))
        for epoch in range(1, 101):
            model.train()
            train_loss = 0.0
            for index in torch.randperm(len(y_tr), generator=generator).split(64):
                optimizer.zero_grad()
                logits = model(*(array[index] for array in train_input))
                point_losses = binary_cross_entropy_with_logits(logits, y_tr[index], reduction="none")
                loss = (point_losses * weights[index]).mean()
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(index)
            logits = predict_logits(model, valid_input)
            probability = torch.from_numpy(logits).sigmoid().numpy()
            true_ap = float(average_precision_score(y_true, probability[true_indices]))
            expanded_ap = float(average_precision_score(y_va, probability))
            true_bce = bce_from_logits(logits[true_indices], y_true)
            expanded_bce = bce_from_logits(logits, y_va)
            table.writerow((epoch, train_loss / len(y_tr), true_bce, expanded_bce, true_ap, expanded_ap))
            handle.flush()
            if true_ap > best_ap:
                best_ap, best_epoch = true_ap, epoch
                best_state = {name: value.clone() for name, value in model.state_dict().items()}
            print(f"{experiment} {source} epoch {epoch}: train={train_loss / len(y_tr):.8f}, val={true_bce:.8f}, AP={true_ap:.6f}", flush=True)
            if epoch - best_epoch >= 10:
                break

    model.load_state_dict(best_state)
    logits = predict_logits(model, valid_input)
    pred = torch.from_numpy(logits).sigmoid().numpy()
    true_pred = pred[true_indices]
    threshold = max(
        np.unique(true_pred),
        key=lambda value: (matthews_corrcoef(y_true, true_pred >= value), -abs(value - 0.5)),
    )
    prediction_path = out / "validation_predictions.tsv"
    with prediction_path.open("x", newline="") as handle:
        table = csv.writer(handle, delimiter="\t")
        table.writerow(("expanded_id", "original_id", "group", "label", "probability", "true_point"))
        table.writerows(
            (row["id"], row["original_id"], row["group"], row["label"], float(probability), int(row["true_point"]))
            for row, probability in zip(va, pred, strict=True)
        )
    np.savez(out / "b0_weights.npz", **{key: value.numpy() for key, value in best_state.items()})
    accepted_summary = json.loads((accepted / "summary.json").read_text())
    prediction_hash = file_sha(prediction_path)
    weight_hash = file_sha(out / "b0_weights.npz")
    accepted_prediction_hash = file_sha(accepted / "validation_predictions.tsv")
    accepted_weight_hash = file_sha(accepted / "b0_weights.npz")
    identical = (
        prediction_hash == accepted_prediction_hash
        and weight_hash == accepted_weight_hash
        and best_epoch == accepted_summary["best_epoch"]
        and epoch == accepted_summary["epochs"]
    )
    summary = {
        "experiment": experiment,
        "source": source,
        "seed": 42,
        "outer_fold": 0,
        "epochs": epoch,
        "best_epoch": best_epoch,
        "validation_mcc_threshold": float(threshold),
        "prediction_sha256": prediction_hash,
        "accepted_prediction_sha256": accepted_prediction_hash,
        "weights_sha256": weight_hash,
        "accepted_weights_sha256": accepted_weight_hash,
        "identical_to_accepted": identical,
        "outer_holdout_scored": 0,
        "source_code_sha256": sha(Path(__file__).read_bytes()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not identical:
        raise RuntimeError(f"Curve replay differs from accepted run: {experiment} {source}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("first", "second"), required=True)
    parser.add_argument("--source", choices=("LLPSense", "RNAPSEC"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--accepted", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.experiment, args.source, args.data, args.features, args.accepted, args.out)))


if __name__ == "__main__":
    main()
