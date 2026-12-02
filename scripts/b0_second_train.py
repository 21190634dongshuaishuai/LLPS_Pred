"""Train the second B0: direct full-feature fusion without projections or masks."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from sklearn.metrics import average_precision_score, matthews_corrcoef
from torch.nn.functional import binary_cross_entropy_with_logits

from b0_full_data import read_fold
from b0_full_train import (
    load_features,
    make_components,
    predict,
    scores,
    transformed_conditions,
)
from b0_train import original_observation_weights, standardize_conditions
from rebuild_bertig import sha

FIRST_RUN = "/data/m252202014/LLPS-Pred/b0_20261202_full_author_v4"


class B0Direct(nn.Module):
    """One shared fusion head; no component-specific linear projection."""

    def __init__(self, input_width: int) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(input_width, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )

    def forward(self, conditions: torch.Tensor, *components: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([*components, conditions], dim=-1)).squeeze(-1)


def prepare_conditions(source: str, tr: list[dict], va: list[dict]) -> tuple[torch.Tensor, torch.Tensor, dict]:
    raw_train = transformed_conditions(source, tr)
    raw_valid = transformed_conditions(source, va)
    # The second protocol removes only the all-zero network input, not missing-value detection.
    if not np.isfinite(raw_train).all() or not np.isfinite(raw_valid).all():
        raise ValueError("Second B0 requires finite conditions; review any newly detected missing value")
    train_full, valid_full, scaling = standardize_conditions(raw_train, raw_valid)
    width = raw_train.shape[1]
    if np.any(train_full[:, width:]) or np.any(valid_full[:, width:]):
        raise ValueError("The second experiment expects the inherited all-zero masks")
    scaling["missing_mask_input"] = False
    scaling["all_conditions_finite"] = True
    return torch.from_numpy(train_full[:, :width]), torch.from_numpy(valid_full[:, :width]), scaling


def train(data: Path, source: str, outer_fold: int, features: Path, out: Path, seed: int, max_epochs: int) -> dict:
    start = time.monotonic()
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
        raise ValueError("The development fold lacks required class coverage")

    x_train, x_valid, scaling = prepare_conditions(source, tr, va)
    train_input = [x_train, *make_components(source, tr, originals, embeddings)]
    validation_input = [x_valid, *make_components(source, va, originals, embeddings)]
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

    input_width = sum(array.shape[1] for array in train_input)
    model = B0Direct(input_width)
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
                print(f"{source} second B0 epoch {epoch}/{max_epochs}, validation true-point AP {true_ap:.6f}", flush=True)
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
        "scope": "complete_author_binary_b0_second_direct_fusion",
        "source": source,
        "seed": seed,
        "outer_fold": outer_fold,
        "paired_first_run": FIRST_RUN,
        "original_records_sha256": audit["original_records_sha256"],
        "model_inputs_sha256": audit["model_inputs_sha256"],
        "pooled_sha256": feature_summary["pooled_sha256"],
        "train_code_sha256": sha(Path(__file__).read_bytes()),
        "torch": str(torch.__version__),
        "architecture": "direct full-feature concat; no component projections; no missing-mask input",
        "input_width": input_width,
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
