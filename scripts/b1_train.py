"""B1 first-round training: condition-independent relation branch on the accepted B0 protocol.

Protocol fixed by the Study-1 architecture page (B1 first-round section):

* Data: LLPSense only, complete author data, outer fold 0 development, the fixed
  seed-2026 acceptance split, pooled features and residue-level ProtT5 caches reused
  from the accepted B0 run (no re-extraction, no new data, outer test stays sealed).
* Training: AdamW(lr=3e-4, weight_decay=1e-4), Dropout 0.1, batch size 64, seed 42,
  original-observation-equal BCE, evaluation every 100 global steps, step 0 kept as an
  untrained diagnostic only, checkpoints selected by trapezoidal true-point AUPRC,
  2,000-step first-round budget.
* Relation batches: within each optimization step the relation readout is computed once
  per unique construct_id and mapped back to the expanded rows, so gradients from every
  row accumulate on the shared projection and relation weights.
* Diagnostics: g_plus/g_minus distributions, sign-degeneracy fractions, readout
  redundancy, relation-weight norms and gradient norms, construct length statistics.

RNAPSEC is intentionally not implemented here; its RNA encoder selection is still open
and B1 first round validates the relation branch on LLPSense only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from b0_acceptance_split import apply_development_split
from b0_full_data import read_fold
from b0_full_train import load_features, make_components
from b0_second_train import prepare_conditions
from b0_third_train import (
    EarlyStopper,
    choose_threshold,
    metric_bundle,
)
from b0_train import original_observation_weights
from b1_relation import B1Model, load_residue_store
from rebuild_bertig import sha


def construct_sequences(original_rows: list[dict], source: str, used_ids: set[str]) -> dict[str, str]:
    """Map each used construct_id to its audited sequence, rejecting contradictions.

    Several original observations can share one construct (same sequence under
    different conditions); the mapping must be unique or the relation branch would
    silently average over different molecules.
    """
    mapping: dict[str, str] = {}
    for record in original_rows:
        cid = record.get("construct_id")
        if record["source"] != source or cid not in used_ids:
            continue
        sequence = record["sequence"]
        if cid in mapping and mapping[cid] != sequence:
            raise ValueError(f"Construct {cid} maps to two different audited sequences")
        mapping[cid] = sequence
    if set(mapping) != used_ids:
        raise ValueError("Construct-to-sequence mapping does not cover all used constructs")
    return mapping


def b1_logits(model: torch.nn.Module, store, pooled: torch.Tensor, conditions: torch.Tensor,
              row_cids: list[str], device: str, chunk_rows: int | None) -> np.ndarray:
    """Per-row logits with per-batch construct deduplication for the relation branch.

    Evaluation batches mirror the B0 4096-row batching; inside each batch every unique
    construct computes its relation readout once and expanded rows reuse the value
    (the branch is sequence-only, so this reuse is exact for a fixed checkpoint).
    """
    outputs: list[torch.Tensor] = []
    batch_rows = 4096
    with torch.inference_mode():
        for start in range(0, len(row_cids), batch_rows):
            batch_cids = row_cids[start:start + batch_rows]
            unique_cids = list(dict.fromkeys(batch_cids))
            position = {cid: index for index, cid in enumerate(unique_cids)}
            mapping = torch.tensor([position[cid] for cid in batch_cids], device=device)
            features, valid_len = store.padded_batch(unique_cids)
            readout = model.relation_readout(features.to(device), valid_len.to(device), chunk_rows)
            b0_features = torch.cat(
                [pooled[start:start + batch_rows], conditions[start:start + batch_rows]], dim=1
            ).to(device)
            outputs.append(model.fusion_logits(b0_features, readout[mapping]).cpu())
    return torch.cat(outputs).numpy()


def evaluate_split_b1(model: torch.nn.Module, store, pooled: torch.Tensor, conditions: torch.Tensor,
                      rows: list[dict], device: str, chunk_rows: int | None, prefix: str) -> tuple[dict, np.ndarray]:
    """Scope metrics (true/expanded/derived) matching the B0 evaluation contract.

    Validation runs inside the optimization loop; training mode is always restored so
    subsequent updates keep Dropout active.
    """
    model.eval()
    logits = b1_logits(model, store, pooled, conditions, [row["construct_id"] for row in rows], device, chunk_rows)
    labels = np.array([row["label"] for row in rows])
    indices = {
        "true": np.array([i for i, row in enumerate(rows) if row["true_point"]]),
        "expanded": np.arange(len(rows)),
        "derived": np.array([i for i, row in enumerate(rows) if not row["true_point"]]),
    }
    metrics: dict = {}
    for scope, selected in indices.items():
        if not len(selected):
            continue
        scoped_rows = [rows[int(i)] for i in selected]
        for name, value in metric_bundle(scoped_rows, labels[selected], logits[selected]).items():
            metrics[f"{prefix}_{scope}_{name}"] = value
    model.train()
    return metrics, logits


def evaluate_checkpoint_b1(model: torch.nn.Module, store, train_pooled: torch.Tensor, train_conditions: torch.Tensor,
                           tr: list[dict], valid_pooled: torch.Tensor, valid_conditions: torch.Tensor,
                           va: list[dict], device: str, chunk_rows: int | None) -> dict:
    train_metrics, _ = evaluate_split_b1(model, store, train_pooled, train_conditions, tr, device, chunk_rows, "train")
    valid_metrics, _ = evaluate_split_b1(model, store, valid_pooled, valid_conditions, va, device, chunk_rows, "validation")
    return {**train_metrics, **valid_metrics}


def collect_readouts(model: torch.nn.Module, store, pooled: torch.Tensor, conditions: torch.Tensor,
                     rows: list[dict], device: str, chunk_rows: int | None) -> np.ndarray:
    """Collect the fixed-checkpoint relation readout per row for degeneracy diagnostics."""
    model.eval()
    readouts: list[torch.Tensor] = []
    batch_rows = 4096
    row_cids = [row["construct_id"] for row in rows]
    with torch.inference_mode():
        for start in range(0, len(row_cids), batch_rows):
            batch_cids = row_cids[start:start + batch_rows]
            unique_cids = list(dict.fromkeys(batch_cids))
            position = {cid: index for index, cid in enumerate(unique_cids)}
            mapping = torch.tensor([position[cid] for cid in batch_cids], device=device)
            features, valid_len = store.padded_batch(unique_cids)
            readout = model.relation_readout(features.to(device), valid_len.to(device), chunk_rows)
            readouts.append(readout[mapping].cpu())
    model.train()
    return torch.cat(readouts).numpy()


def readout_statistics(model: torch.nn.Module, store, pooled: torch.Tensor, conditions: torch.Tensor,
                       rows: list[dict], device: str, chunk_rows: int | None) -> dict:
    """Distributions and degeneracy checks for g_plus/g_minus (page section 5).

    A zero g_plus means every relation value of that row is <= 0 (all-negative
    degeneracy); a zero g_minus means all >= 0. A near-constant two-dim readout or a
    Pearson correlation close to 1 flags redundancy; the numbers are reported, not
    interpreted as biological interaction strengths.
    """
    readouts = collect_readouts(model, store, pooled, conditions, rows, device, chunk_rows)
    g_plus, g_minus = readouts[:, 0], readouts[:, 1]
    plus_zero = float(np.mean(np.abs(g_plus) < 1e-8))
    minus_zero = float(np.mean(np.abs(g_minus) < 1e-8))
    if float(np.std(g_plus)) < 1e-12 or float(np.std(g_minus)) < 1e-12:
        correlation = float("nan")
    else:
        correlation = float(np.corrcoef(g_plus, g_minus)[0, 1])
    return {
        "rows": len(rows),
        "g_plus_mean": float(np.mean(g_plus)),
        "g_plus_std": float(np.std(g_plus)),
        "g_plus_min": float(np.min(g_plus)),
        "g_plus_max": float(np.max(g_plus)),
        "g_minus_mean": float(np.mean(g_minus)),
        "g_minus_std": float(np.std(g_minus)),
        "g_minus_min": float(np.min(g_minus)),
        "g_minus_max": float(np.max(g_minus)),
        "g_plus_all_negative_fraction": plus_zero,
        "g_minus_all_positive_fraction": minus_zero,
        "g_plus_g_minus_pearson": correlation,
        "constant_readout": bool(plus_zero == 1.0 and minus_zero == 1.0),
    }


def relation_weight_diagnostics(model: torch.nn.Module, last_grad_norm: float | None,
                                grad_norm_sum: float, grad_updates: int) -> dict:
    """Learnable diagonal relation weights and their final/mean gradient norms."""
    weights = model.relation.w.detach()
    return {
        "l2_norm": float(weights.norm()),
        "min": float(weights.min()),
        "max": float(weights.max()),
        "mean_abs": float(weights.abs().mean()),
        "zero_entries": int((weights == 0).sum()),
        "final_grad_norm": last_grad_norm,
        "mean_grad_norm": float(grad_norm_sum / grad_updates) if grad_updates else None,
    }


def length_statistics(sequences: dict[str, str]) -> dict:
    """Actual construct length distribution, required before fixing long-sequence batching."""
    lengths = np.array([len(sequence) for sequence in sequences.values()], dtype=np.int64)
    return {
        "constructs": int(lengths.size),
        "total_residues": int(lengths.sum()),
        "max_length": int(lengths.max()),
        "mean_length": float(lengths.mean()),
        "p95_length": float(np.percentile(lengths, 95)),
    }


def train(data: Path, source: str, outer_fold: int, features: Path, out: Path, seed: int,
          lr: float, dropout: float, weight_decay: float, batch_size: int,
          max_steps: int, eval_every_steps: int, patience_checks: int,
          readout_mode: str, device: str, chunk_rows_arg: int,
          development_split: Path | None = None) -> dict:
    start = time.monotonic()
    if device == "cuda":
        # Required before the first cuBLAS call for use_deterministic_algorithms(True).
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be 'cpu' or 'cuda'")
    chunk_rows = None if chunk_rows_arg == 0 else chunk_rows_arg
    if chunk_rows is not None and chunk_rows < 1:
        raise ValueError("chunk-rows must be positive or 0 (disable chunking)")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)

    original_rows, rows, audit = read_fold(data, source, outer_fold)
    originals = {row["id"]: row for row in original_rows}
    embeddings = load_features(features, source, outer_fold, audit)
    used = {row["construct_id"] for row in rows}
    expected_hashes = {
        row["construct_id"]: sha(row["sequence"].encode())
        for row in original_rows if row["source"] == source and row["construct_id"] in used
    }
    feature_summary = json.loads((features / "embedding_summary.json").read_text())
    if set(embeddings) != used or feature_summary["model_input_sha256"] != expected_hashes:
        raise ValueError("Construct-to-embedding mapping differs from the audited sequences")
    sequences = construct_sequences(original_rows, source, used)
    store = load_residue_store(features, used, sequences)

    split_metadata = {}
    if development_split is None:
        tr = [row for row in rows if row["split_by_fold"][str(outer_fold)] == "train"]
        va = [row for row in rows if row["split_by_fold"][str(outer_fold)] == "validation"]
    else:
        mapping_file = json.loads(development_split.read_text())
        mapping_file["file_sha256"] = sha(development_split.read_bytes())
        tr, va, split_metadata = apply_development_split(rows, mapping_file, audit, outer_fold, source)
    true_va = [row for row in va if row["true_point"]]
    if not tr or not true_va or {row["label"] for row in tr} != {0, 1} or {row["label"] for row in true_va} != {0, 1}:
        raise ValueError("Development fold lacks class coverage")

    train_conditions, valid_conditions, scaling = prepare_conditions(source, tr, va)
    train_components = make_components(source, tr, originals, embeddings)
    valid_components = make_components(source, va, originals, embeddings)
    train_pooled = torch.cat(train_components, dim=1)
    valid_pooled = torch.cat(valid_components, dim=1)
    input_width = train_pooled.shape[1] + train_conditions.shape[1]

    y_tr = torch.tensor([row["label"] for row in tr], dtype=torch.float32)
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
    weights = torch.from_numpy(weights_np.astype(np.float32))

    model = B1Model(input_width, readout_mode=readout_mode, dropout=dropout)
    model = model.to(device)
    relation_branch_params = sum(parameter.numel() for name, parameter in model.named_parameters() if name.startswith("relation."))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed)
    stopper = EarlyStopper(patience_checks)
    out.mkdir(parents=True, exist_ok=False)
    step, epoch, stop = 0, 1, False
    stop_reason = "max_steps"
    grad_norm_sum, grad_updates, last_grad_norm = 0.0, 0, None
    with (out / "batch_history.tsv").open("x", newline="") as batch_handle:
        batch_table = csv.writer(batch_handle, delimiter="\t")
        batch_table.writerow(("global_step", "epoch", "batch_size", "unique_constructs", "train_batch_weighted_bce"))
        eval_rows = []
        initial = evaluate_checkpoint_b1(
            model, store, train_pooled, train_conditions, tr, valid_pooled, valid_conditions, va, device, chunk_rows
        )
        eval_rows.append({"global_step": 0, "epoch": 0, **initial})
        while step < max_steps and not stop:
            for index in torch.randperm(len(y_tr), generator=generator).split(batch_size):
                model.train()
                optimizer.zero_grad()
                batch_index = index.tolist()
                batch_cids = [tr[row]["construct_id"] for row in batch_index]
                unique_cids = list(dict.fromkeys(batch_cids))
                position = {cid: order for order, cid in enumerate(unique_cids)}
                mapping = torch.tensor([position[cid] for cid in batch_cids], device=device)
                features_batch, valid_len = store.padded_batch(unique_cids)
                readout = model.relation_readout(features_batch.to(device), valid_len.to(device), chunk_rows)
                b0_features = torch.cat(
                    [train_pooled[index], train_conditions[index]], dim=1
                ).to(device)
                logits = model.fusion_logits(b0_features, readout[mapping])
                losses = binary_cross_entropy_with_logits(logits, y_tr[index].to(device), reduction="none")
                loss = (losses * weights[index].to(device)).mean()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training objective")
                loss.backward()
                grad_norm = model.relation.w.grad
                last_grad_norm = float(grad_norm.norm()) if grad_norm is not None else None
                if last_grad_norm is not None:
                    grad_norm_sum += last_grad_norm
                    grad_updates += 1
                optimizer.step()
                step += 1
                batch_table.writerow((step, epoch, len(index), len(unique_cids), loss.item()))
                if step % eval_every_steps == 0 or step == max_steps:
                    metrics = evaluate_checkpoint_b1(
                        model, store, train_pooled, train_conditions, tr,
                        valid_pooled, valid_conditions, va, device, chunk_rows
                    )
                    eval_rows.append({"global_step": step, "epoch": epoch, **metrics})
                    stop = stopper.update(step, metrics["validation_true_auprc"], model)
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
    restored = evaluate_checkpoint_b1(
        model, store, train_pooled, train_conditions, tr, valid_pooled, valid_conditions, va, device, chunk_rows
    )
    _, valid_logits = evaluate_split_b1(
        model, store, valid_pooled, valid_conditions, va, device, chunk_rows, "validation"
    )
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
            (row["id"], row["original_id"], row["group"], row["label"], int(row["true_point"]),
             float(logit), float(probability))
            for row, logit, probability in zip(va, valid_logits, valid_probability, strict=True)
        )
    np.savez(out / "b1_weights.npz", **{name: value.cpu().numpy() for name, value in model.state_dict().items()})
    train_readout_stats = readout_statistics(
        model, store, train_pooled, train_conditions, tr, device, chunk_rows
    )
    valid_readout_stats = readout_statistics(
        model, store, valid_pooled, valid_conditions, va, device, chunk_rows
    )
    summary = {
        "scope": "b1_first_round_relation_branch",
        "source": source,
        "seed": seed,
        "outer_fold": outer_fold,
        "original_records_sha256": audit["original_records_sha256"],
        "model_inputs_sha256": audit["model_inputs_sha256"],
        "pooled_sha256": feature_summary["pooled_sha256"],
        "train_code_sha256": sha(Path(__file__).read_bytes()),
        "torch": str(torch.__version__),
        "architecture": (
            "B0Direct path preserved; frozen ProtT5 residues + 21-col one-hot -> "
            "Linear(1045,32)+LayerNorm -> single-channel diagonal bilinear relation -> "
            "fixed ReLU split readout [g_plus, g_minus]; head input width +2; "
            "condition-independent relation branch"
        ),
        "readout_mode": readout_mode,
        "relation_dim": model.relation.relation_dim,
        "chunk_rows": chunk_rows,
        "device": device,
        "input_width": input_width,
        "params": sum(parameter.numel() for parameter in model.parameters()),
        "relation_branch_params": relation_branch_params,
        "relation_length_stats": length_statistics(sequences),
        "lr": lr,
        "dropout": dropout,
        "weight_decay": weight_decay,
        "batch_size": batch_size,
        "max_steps": max_steps,
        "eval_every_steps": eval_every_steps,
        "patience_checks": patience_checks,
        "total_steps": step,
        "best_global_step": stopper.best_step,
        "best_auprc": stopper.best_auprc,
        "stop_reason": stop_reason,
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
        "relation_weights": relation_weight_diagnostics(model, last_grad_norm, grad_norm_sum, grad_updates),
        "train_readout_diagnostics": train_readout_stats,
        "validation_readout_diagnostics": valid_readout_stats,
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
    parser.add_argument("--source", choices=("LLPSense",), default="LLPSense",
                        help="B1 first round validates the relation branch on LLPSense only; "
                             "RNAPSEC waits for the RNA encoder selection")
    parser.add_argument("--outer-fold", type=int, default=0)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--development-split", type=Path,
                        help="Fixed seed-2026 acceptance split produced by b0_acceptance_split.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=2000,
                        help="First-round budget mirrors the accepted B0 run")
    parser.add_argument("--eval-every-steps", type=int, default=100)
    parser.add_argument("--patience-checks", type=int, default=20)
    parser.add_argument("--readout-mode", choices=("pairwise", "global"), default="pairwise",
                        help="'pairwise' trains B1; 'global' trains the capacity-matched B1-Global control")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--chunk-rows", type=int, default=1024,
                        help="Row-chunk size for long-sequence relation computation; 0 disables chunking")
    args = parser.parse_args()
    if args.lr <= 0 or args.weight_decay < 0 or not 0 <= args.dropout < 1:
        parser.error("Invalid optimizer or dropout setting")
    if min(args.batch_size, args.max_steps, args.eval_every_steps, args.patience_checks) < 1:
        parser.error("Step and batch settings must be positive")
    print(json.dumps(train(
        args.data, args.source, args.outer_fold, args.features, args.out, args.seed,
        args.lr, args.dropout, args.weight_decay, args.batch_size,
        args.max_steps, args.eval_every_steps, args.patience_checks,
        args.readout_mode, args.device, args.chunk_rows,
        development_split=args.development_split,
    )))


if __name__ == "__main__":
    main()
