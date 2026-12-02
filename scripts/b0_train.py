"""Fit the B0 core using the audited development split of one task."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits

from b0_data import AMINO_ACIDS, expand_conditions, read_development
from rebuild_bertig import sha


def original_observation_weights(parent: np.ndarray) -> np.ndarray:
    _, inverse, counts = np.unique(parent, return_inverse=True, return_counts=True)
    if not len(counts):
        raise ValueError("Empty set of original observations")
    return len(parent) / (len(counts) * counts[inverse])


def standardize_conditions(
    train: np.ndarray, validation: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict]:
    valid = np.isfinite(train)
    count = valid.sum(axis=0)
    denominator = np.maximum(count, 1)
    mean = np.where(valid, train, 0).sum(axis=0) / denominator
    variance = np.square(np.where(valid, train - mean, 0)).sum(axis=0) / denominator
    scale = np.where(variance > 0, np.sqrt(variance), 1)

    def transform(x: np.ndarray) -> np.ndarray:
        missing = ~np.isfinite(x)
        x = np.where(missing | (count == 0), 0, (x - mean) / scale)
        return np.concatenate([x, missing], axis=1).astype(np.float32)

    return transform(train), transform(validation), {
        "mean": mean.tolist(), "scale": scale.tolist(), "valid_train_values": count.tolist(),
    }


class B0(nn.Module):
    """Separate linear maps for each sequence component; same head for both tasks."""

    def __init__(self, components: tuple[int, ...], condition_width: int) -> None:
        super().__init__()
        self.projections = nn.ModuleList(nn.Linear(width, 128) for width in components)
        self.head = nn.Sequential(
            nn.Linear(128 * len(components) + condition_width, 128),
            nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1),
        )

    def forward(self, conditions: torch.Tensor, *components: torch.Tensor) -> torch.Tensor:
        projected = [layer(x) for layer, x in zip(self.projections, components, strict=True)]
        return self.head(torch.cat([*projected, conditions], dim=-1)).squeeze(-1)


def development_inputs(
    source: str, rows: list[dict], embeddings: dict[str, np.ndarray], seed: int
) -> dict[str, tuple]:
    data: dict[str, tuple] = {}
    for split in ("train", "validation"):
        originals = [r for r in rows if r["split"] == split]
        if {r["label"] for r in originals} != {0, 1}:
            raise ValueError(f"{source} {split} requires both classes")
        conditions, points = [], []
        for i, r in enumerate(originals):
            expanded = expand_conditions(source, r["conditions"], seed + i)
            if not expanded or (split == "validation" and len(expanded) != 1):
                raise ValueError(f"Unexpected conditions for {split}: {r['id']}")
            conditions.extend(expanded)
            points.extend([i] * len(expanded))
        parent = np.array(points)
        component_rows = [np.stack([embeddings[r["construct_id"]] for r in originals])]
        if source == "RNAPSEC":
            component_rows.append(np.array([r["rna_composition"] for r in originals], np.float32))
        components = [torch.from_numpy(a[parent]) for a in component_rows]
        labels = torch.tensor([r["label"] for r in originals], dtype=torch.float32)[parent]
        data[split] = (originals, np.array(conditions, dtype=np.float64), parent, components, labels)
    return data


def train(
    data: Path, source: str, features: Path, out: Path, seed: int, max_epochs: int
) -> dict:
    start = time.monotonic()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rows, audit = read_development(data, source)
    feature_summary = json.loads((features / "embedding_summary.json").read_text())
    pooled = features / "pooled.npz"
    if (feature_summary["source"] != source or feature_summary["records_sha256"] != audit["records_sha256"]
            or feature_summary["pooled_sha256"] != sha(pooled.read_bytes())):
        raise ValueError("Feature cache does not match the audited split")
    with np.load(pooled, allow_pickle=False) as arrays:
        ids, vectors = arrays["construct_ids"], arrays["features"]
        if vectors.shape != (len(ids), 1024 + len(AMINO_ACIDS)) or not np.isfinite(vectors).all():
            raise ValueError("Invalid pooled embedding array")
        embeddings = dict(zip(ids, vectors, strict=True))
    mapping = {r["construct_id"]: sha(r["sequence"].encode()) for r in rows}
    if mapping != feature_summary["model_input_sha256"] or mapping.keys() != embeddings.keys():
        raise ValueError("Construct-to-embedding mapping differs")
    sets = development_inputs(source, rows, embeddings, seed)
    tr, x_tr, parents, c_tr, y_tr = sets["train"]
    va, x_va, _, c_va, y_va = sets["validation"]
    w = original_observation_weights(parents)
    if not np.allclose(np.bincount(parents, weights=w), len(parents) / len(tr), atol=1e-10):
        raise ValueError("Original-observation loss weights are inconsistent")
    weights = torch.from_numpy(w.astype(np.float32))
    x_train, x_valid, scaling = standardize_conditions(x_tr, x_va)
    train_input = [torch.from_numpy(x_train), *c_tr]
    validation_input = [torch.from_numpy(x_valid), *c_va]
    model = B0(tuple(c.shape[1] for c in c_tr), x_train.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)
    out.mkdir(parents=True, exist_ok=False)
    best_ap, best_epoch, best_state = -math.inf, 0, {}
    batch_size, patience = 64, 10
    with (out / "history.tsv").open("x", newline="") as handle:
        table = csv.writer(handle, delimiter="\t")
        table.writerow(("epoch", "train_weighted_bce", "validation_ap"))
        for epoch in range(1, max_epochs + 1):
            model.train()
            train_loss = 0.0
            for index in torch.randperm(len(y_tr), generator=generator).split(batch_size):
                optimizer.zero_grad()
                scores = model(*(array[index] for array in train_input))
                point_losses = binary_cross_entropy_with_logits(scores, y_tr[index], reduction="none")
                loss = (point_losses * weights[index]).mean()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training objective")
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(index)
            model.eval()
            with torch.inference_mode():
                prob = model(*validation_input).sigmoid().numpy()
            ap = float(average_precision_score(y_va.numpy(), prob))
            if ap > best_ap:
                best_ap, best_epoch = ap, epoch
                best_state = {name: value.clone() for name, value in model.state_dict().items()}
            table.writerow((epoch, train_loss / len(y_tr), ap))
            handle.flush()
            if epoch == 1 or epoch % 10 == 0:
                print(f"{source} epoch {epoch}/{max_epochs}, validation AP {ap:.6f}", flush=True)
            if epoch - best_epoch >= patience:
                break
    model.load_state_dict(best_state)
    with torch.inference_mode():
        pred = model(*validation_input).sigmoid().numpy()
    y = y_va.numpy()
    # Threshold selection on the development fold, with a deterministic tie break.
    threshold = max(np.unique(pred), key=lambda t: (matthews_corrcoef(y, pred >= t), -abs(t - 0.5)))
    with (out / "validation_predictions.tsv").open("x", newline="") as handle:
        table = csv.writer(handle, delimiter="\t")
        table.writerow(("observation", "group", "label", "probability"))
        table.writerows((r["id"], r["group"], r["label"], float(p)) for r, p in zip(va, pred, strict=True))
    np.savez(out / "b0_weights.npz", **{k: v.numpy() for k, v in best_state.items()})
    summary = {
        "scope": audit["scope"], "source": source, "seed": seed, "outer_fold": audit["outer_fold"],
        "records_sha256": audit["records_sha256"], "pooled_sha256": feature_summary["pooled_sha256"],
        "train_code_sha256": sha(Path(__file__).read_bytes()), "torch": str(torch.__version__),
        "original_train": len(tr), "weighted_train_points": len(y_tr), "validation_points": len(va),
        "validation_groups": len({r["group"] for r in va}), "preprocessing": scaling,
        "epochs": epoch, "best_epoch": best_epoch, "params": sum(p.numel() for p in model.parameters()),
        "validation_ap": best_ap, "validation_prevalence": float(y.mean()),
        "validation_auroc": float(roc_auc_score(y, pred)), "validation_mcc": float(matthews_corrcoef(y, pred >= threshold)),
        "validation_mcc_threshold": float(threshold), "outer_holdout_scored": 0,
        "validation_predictions_sha256": sha((out / "validation_predictions.tsv").read_bytes()),
        "seconds": round(time.monotonic() - start, 2),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--source", choices=("LLPSense", "RNAPSEC"), required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=100)
    args = parser.parse_args()
    if args.max_epochs < 1:
        parser.error("--max-epochs must be positive")
    print(json.dumps(train(args.data, args.source, args.features, args.out, args.seed, args.max_epochs)))


if __name__ == "__main__":
    main()
