"""Create the fixed seed-2026 LLPSense acceptance split within outer-fold-0 development."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from b0_data import balanced_folds
from b0_full_data import read_fold
from rebuild_bertig import sha


def role_counts(originals: list[dict], models: list[dict], role: str) -> dict:
    original = [row for row in originals if row.get("acceptance_role") == role]
    expanded = [row for row in models if row["acceptance_role"] == role]
    return {
        "original_rows": len(original),
        "original_rows_with_model_input": sum(row["has_model_input"] for row in original),
        "positive": sum(row["label"] for row in original),
        "negative": len(original) - sum(row["label"] for row in original),
        "groups": len({row["group"] for row in original}),
        "true_points": sum(row["true_point"] for row in original),
        "positive_true_points": sum(row["label"] for row in original if row["true_point"]),
        "model_inputs": len(expanded),
        "derived_inputs": sum(not row["true_point"] for row in expanded),
    }


def apply_development_split(rows: list[dict], mapping: dict, audit: dict, outer_fold: int, source: str) -> tuple[list[dict], list[dict], dict]:
    if (
        mapping.get("schema") != "llpsense_acceptance_split_v1"
        or mapping["outer_fold"] != outer_fold
        or mapping["source"] != source
        or mapping["original_records_sha256"] != audit["original_records_sha256"]
        or mapping["model_inputs_sha256"] != audit["model_inputs_sha256"]
    ):
        raise ValueError("Development split does not match the audited data")
    roles = mapping["role_by_original_id"]
    missing = sorted({row["original_id"] for row in rows} - set(roles))
    if missing:
        raise ValueError(f"Development split misses original records: {missing[:5]}")
    train = [row for row in rows if roles[row["original_id"]] == "train"]
    validation = [row for row in rows if roles[row["original_id"]] == "validation"]
    if not train or not validation or len(train) + len(validation) != len(rows):
        raise ValueError("Development split does not cover exactly the old development inputs")
    train_groups = {row["group"] for row in train}
    validation_groups = {row["group"] for row in validation}
    if train_groups & validation_groups:
        raise ValueError("Protected group crosses the new Train/Validation roles")
    if {row["label"] for row in train} != {0, 1}:
        raise ValueError("New Train lacks binary class coverage")
    if {row["label"] for row in validation if row["true_point"]} != {0, 1}:
        raise ValueError("New Validation true points lack binary class coverage")
    return train, validation, {
        "development_split_sha256": mapping["file_sha256"],
        "development_split_seed": mapping["seed"],
    }


def create_split(data: Path, out: Path, seed: int) -> dict:
    originals, models, audit = read_fold(data, "LLPSense", 0)
    indices = np.array([
        i for i, row in enumerate(originals)
        if row["source"] == "LLPSense" and row["split_by_fold"]["0"] in ("train", "validation")
    ])
    assignments = balanced_folds(originals, indices, seed, validation_only=True)
    for index, assignment in zip(indices, assignments, strict=True):
        originals[int(index)]["acceptance_role"] = "validation" if assignment == 0 else "train"
    by_id = {row["id"]: row for row in originals}
    for row in models:
        row["acceptance_role"] = by_id[row["original_id"]]["acceptance_role"]
    train_groups = {row["group"] for row in originals if row.get("acceptance_role") == "train"}
    validation_groups = {row["group"] for row in originals if row.get("acceptance_role") == "validation"}
    if train_groups & validation_groups:
        raise RuntimeError("New acceptance groups overlap")
    role_by_group = {group: "train" for group in sorted(train_groups)}
    role_by_group.update({group: "validation" for group in sorted(validation_groups)})
    result = {
        "schema": "llpsense_acceptance_split_v1",
        "seed": seed,
        "candidate_seeds_evaluated": 24,
        "outer_fold": 0,
        "source": "LLPSense",
        "original_records_sha256": audit["original_records_sha256"],
        "model_inputs_sha256": audit["model_inputs_sha256"],
        "role_by_group": role_by_group,
        "role_by_original_id": {row["id"]: row["acceptance_role"] for row in originals if "acceptance_role" in row},
        "counts": {role: role_counts(originals, models, role) for role in ("train", "validation")},
        "source_code_sha256": sha(Path(__file__).read_bytes()),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    result["file_sha256"] = sha(out.read_bytes())
    apply_development_split(models, result, audit, 0, "LLPSense")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    result = create_split(args.data, args.out, args.seed)
    print(json.dumps({"counts": result["counts"], "file_sha256": result["file_sha256"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
