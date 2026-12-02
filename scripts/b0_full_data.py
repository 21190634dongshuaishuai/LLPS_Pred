"""Audit and partition the complete author-released B0 datasets."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from b0_data import (
    AMINO_ACIDS,
    BASES,
    LLPSENSE_FIELDS,
    RNAPSEC_FIELDS,
    balanced_folds,
    condition_quantity,
    group_sequences,
    read_rnapsec_conditions,
)
from rebuild_bertig import accession, sha, table_dicts, xlsx_tables

SCALES = (1000.0, 14.0, 60.0, 50.0, 2000.0, 1000.0, *([50.0] * 6), 10.0)


def load_object_npz(path: Path) -> np.ndarray:
    """Load the author's EasyDict objects without changing either conda environment."""
    module = types.ModuleType("easydict")
    module.EasyDict = type(
        "EasyDict",
        (dict,),
        {
            "__getattr__": dict.__getitem__,
            "__setattr__": dict.__setitem__,
            "__setstate__": dict.update,
        },
    )
    previous = sys.modules.get("easydict")
    sys.modules["easydict"] = module
    try:
        with np.load(path, allow_pickle=True) as archive:
            return archive["data"]
    finally:
        if previous is None:
            sys.modules.pop("easydict", None)
        else:
            sys.modules["easydict"] = previous


def encode_protein(sequence: str) -> str:
    body = "".join(sequence.split()).upper()
    if not body:
        raise ValueError("Empty protein construct")
    return "".join(aa if aa in AMINO_ACIDS else "X" for aa in body)


def sequence_cell_parts(cell: str) -> tuple[str, str]:
    lines = cell.strip().splitlines()
    if not lines:
        raise ValueError("Empty protein FASTA cell")
    first = lines[0].strip()
    has_header = (
        first.startswith(">")
        or first.startswith(("sp|", "tr|"))
        or "|length=" in first
        or "|residues=" in first
    )
    # Preserve semicolons inside construct metadata; they are not sequence separators.
    header = first[1:] if first.startswith(">") else first if has_header else ""
    body = "".join(lines[1:] if has_header else lines)
    return header, body


def has_multiple_protein_records(cell: str) -> bool:
    lines = cell.strip().splitlines()
    return ";>" in cell or any(line.strip().startswith(">") for line in lines[1:])


def workbook_body(cell: str) -> str:
    return sequence_cell_parts(cell)[1]


def workbook_protein(cell: str) -> tuple[str, str]:
    header, body = sequence_cell_parts(cell)
    return encode_protein(body), accession(header).split("-")[0]


def physical_llpsense(row: dict[str, Any]) -> list[float]:
    values = [
        row["conc"], row["pH"], row["temp"],
        row["salt"][0], row["salt"][1], row["salt"][2],
        *list(row["cagent"]), row["glyc"],
    ]
    if len(values) != 13:
        raise ValueError("LLPSense condition width mismatch")
    physical = [float(value) * scale for value, scale in zip(values, SCALES, strict=True)]
    if not all(math.isfinite(x) and x >= 0 for x in physical):
        raise ValueError("Invalid physical LLPSense condition")
    return physical


def is_true_point(row: dict[str, str]) -> bool:
    quantities = [condition_quantity(str(row[field]), field) for field in LLPSENSE_FIELDS]
    return all(q is None or q[0] == "scalar" for q in quantities)


def read_verified_sources(root: Path) -> tuple[dict[str, bytes], dict]:
    manifest_bytes = (root / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    payloads = {}
    for name, entry in manifest["artifacts"].items():
        payload = (root / name).read_bytes()
        if len(payload) != entry["bytes"] or sha(payload) != entry["sha256"]:
            raise ValueError(f"Source artifact failed size/hash verification: {name}")
        payloads[name] = payload
    payloads["manifest.json"] = manifest_bytes
    return payloads, manifest


def csv_rows(payload: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))


def parent_or_name(parent: str, prefix: str, name: str, fallback: str) -> str:
    if parent:
        return "accession:" + parent
    # Name constraints are conservative; a unique fallback avoids joining unrelated records.
    return f"{prefix}:name:{name}" if name.strip() else fallback


def build_records_from_paths(root: Path, payloads: dict[str, bytes]) -> tuple[list[dict], list[dict], dict]:
    llpsense_rows = list(table_dicts(xlsx_tables(
        payloads["LLPSense/Dataset_LLPSense.xlsx"]
    )["Sheet1"]))
    if len(llpsense_rows) != 3081:
        raise ValueError("Unexpected LLPSense original row count")
    expanded = load_object_npz(root / "LLPSense/Dataset_LLPSense.npz")
    if len(expanded) != 50557:
        raise ValueError("Unexpected LLPSense expanded row count")

    originals: list[dict] = []
    for i, row in enumerate(llpsense_rows):
        sequence, parent = workbook_protein(row["Sequence"])
        label = int(row["label"])
        if label not in (0, 1):
            raise ValueError("Non-binary LLPSense source label")
        originals.append({
            "id": f"LLPSense_original_{i:06}",
            "source": "LLPSense",
            "source_index": i,
            "label": label,
            "sequence": sequence,
            "source_sequence": "".join(workbook_body(row["Sequence"]).split()).upper(),
            "parent": parent_or_name(parent, "LLPSense", row["Protein name"], f"LLPSense:row:{i}"),
            "source_group": "LLPSense:" + row["cluster/group"],
            "true_point": is_true_point(row),
            "source_conditions": [row[field] for field in LLPSENSE_FIELDS],
        })

    by_parent: dict[int, list[dict]] = defaultdict(list)
    for row in expanded:
        by_parent[int(row["seq_id"])].append(row)
    if set(by_parent) - set(range(len(originals))):
        raise ValueError("NPZ seq_id falls outside the original workbook")
    models: list[dict] = []
    for i, rows in sorted(by_parent.items()):
        original = originals[i]
        first = rows[0]
        if any(
            int(row["score"]) != original["label"]
            or "".join(row["seq"].split()).upper() != original["source_sequence"]
            or encode_protein(row["seq"]) != original["sequence"]
            or str(row["group"]) != originals[i]["source_group"].split(":", 1)[1]
            for row in rows
        ):
            raise ValueError(f"Expanded/original mismatch at seq_id={i}")
        if original["true_point"] and len(rows) != 1:
            raise ValueError(f"A scalar original observation has {len(rows)} expanded rows")
        for j, row in enumerate(rows):
            models.append({
                "id": f"LLPSense_expanded_{len(models):06}",
                "source": "LLPSense",
                "original_id": original["id"],
                "source_expanded_index": j,
                "label": original["label"],
                "conditions": physical_llpsense(row),
                "original_observation_weight": 1.0 / len(rows),
                "true_point": original["true_point"],
            })

    missing = sorted(set(range(len(originals))) - set(by_parent))
    for original in originals:
        original["has_model_input"] = int(original["source_index"]) not in missing

    mapping = {
        row["rnapsec_all_col_idx"]: row
        for row in csv_rows(payloads["RNAPSEC/binary_851_source_rows.csv"])
    }
    rnapsec_rows = csv_rows(payloads["RNAPSEC/ml_rnapsec_aa_binary_851.csv"])
    if len(rnapsec_rows) != 851 or set(mapping) != {row["rnapsec_all_col_idx"] for row in rnapsec_rows}:
        raise ValueError("RNAPSEC binary rows and source mapping differ")
    unresolved_rnapsec = []
    for i, row in enumerate(rnapsec_rows):
        idx = row["rnapsec_all_col_idx"]
        label = int(float(row["mor_label"]))
        if label not in (0, 1):
            raise ValueError("Non-binary RNAPSEC label")
        if has_multiple_protein_records(row["protein_sequence"]):
            unresolved_rnapsec.append({
                "id": mapping[idx]["source_record_id"],
                "source_index": int(idx),
                "label": label,
                "source_sha256": sha(row["protein_sequence"].encode()),
                "reason": "multiple protein FASTA records in one author cell; no single-construct input fabricated",
            })
            continue
        source_sequence = "".join(workbook_body(row["protein_sequence"]).split()).upper()
        sequence, sequence_parent = workbook_protein(row["protein_sequence"])
        rna = "".join(row["rna_sequence"].split()).upper()
        if not rna or set(rna) - set(BASES):
            raise ValueError("Unresolved RNA sequence")
        name = row["protein_name"].strip()
        match = re.search(r"(?:sp|tr)\|([^|]+)\|", name)
        parent = sequence_parent or (match[1].split("-")[0] if match else "")
        original = {
            "id": mapping[idx]["source_record_id"],
            "source": "RNAPSEC",
            "source_index": int(idx),
            "label": label,
            "sequence": sequence,
            "source_sequence": source_sequence,
            "parent": parent_or_name(parent, "RNAPSEC", name, f"RNAPSEC:aa:{row['aa_label']}"),
            "source_group": "RNAPSEC:aa:" + row["aa_label"],
            "true_point": True,
            "conditions": read_rnapsec_conditions(row),
            "rna_composition": [rna.count(nt) / len(rna) for nt in BASES],
            "rna_sha256": sha(rna.encode()),
            "rna_length": len(rna),
            "protein_rna_pair_sha256": sha((sequence + "\n" + rna).encode()),
            "source_protein_rna_pair_sha256": sha((source_sequence + "\n" + rna).encode()),
            "has_model_input": True,
        }
        originals.append(original)
        models.append({
            "id": f"RNAPSEC_model_{i:06}",
            "source": "RNAPSEC",
            "original_id": original["id"],
            "source_expanded_index": 0,
            "label": label,
            "conditions": original["conditions"],
            "original_observation_weight": 1.0,
            "true_point": True,
        })

    audit = {
        "llpsense_original_rows": len(llpsense_rows),
        "llpsense_original_label_counts": dict(Counter(r["label"] for r in originals if r["source"] == "LLPSense")),
        "llpsense_expanded_rows": len(expanded),
        "llpsense_expanded_label_counts": dict(Counter(int(row["score"]) for row in expanded)),
        "llpsense_true_points": sum(r["true_point"] for r in originals if r["source"] == "LLPSense"),
        "llpsense_missing_expanded_source_indices": missing,
        "llpsense_missing_expanded_records": [
            {
                "id": originals[i]["id"], "label": originals[i]["label"],
                "true_point": originals[i]["true_point"],
                "reason": "seq_id absent from author NPZ; no replacement input fabricated",
            }
            for i in missing
        ],
        "rnapsec_original_rows": len(rnapsec_rows),
        "rnapsec_label_counts": dict(Counter(int(float(row["mor_label"])) for row in rnapsec_rows)),
        "rnapsec_model_rows": sum(r["source"] == "RNAPSEC" for r in models),
        "rnapsec_model_label_counts": dict(Counter(r["label"] for r in originals if r["source"] == "RNAPSEC")),
        "rnapsec_unresolved_records": unresolved_rnapsec,
        "raw_unique_protein_by_source": {
            source: len({r["source_sequence"] for r in originals if r["source"] == source})
            for source in ("LLPSense", "RNAPSEC")
        },
        "normalized_unique_protein_by_source": {
            source: len({r["sequence"] for r in originals if r["source"] == source})
            for source in ("LLPSense", "RNAPSEC")
        },
        "normalization_changed_records_by_source": {
            source: sum(r["source_sequence"] != r["sequence"] for r in originals if r["source"] == source)
            for source in ("LLPSense", "RNAPSEC")
        },
        "rnapsec_unique_rna": len({r["rna_sha256"] for r in originals if r["source"] == "RNAPSEC"}),
        "rnapsec_unique_protein_rna_pairs": len({r["protein_rna_pair_sha256"] for r in originals if r["source"] == "RNAPSEC"}),
        "rnapsec_source_unique_protein_rna_pairs": len({r["source_protein_rna_pair_sha256"] for r in originals if r["source"] == "RNAPSEC"}),
        "rnapsec_rows_with_repeated_rna": sum(
            count > 1 for count in Counter(r["rna_sha256"] for r in originals if r["source"] == "RNAPSEC").values()
            for _ in range(count)
        ),
    }
    pair_counts = Counter(r["protein_rna_pair_sha256"] for r in originals if r["source"] == "RNAPSEC")
    audit["rnapsec_pair_condition_counts"] = {
        "min": min(pair_counts.values()), "median": float(np.median(list(pair_counts.values()))),
        "max": max(pair_counts.values()),
    }
    return originals, models, audit


def partition(originals: list[dict], models: list[dict], out: Path, mmseqs: str) -> dict:
    audit = group_sequences(originals, mmseqs, out)
    indices = np.arange(len(originals))
    outer = balanced_folds(originals, indices, 42)
    for i, record in enumerate(originals):
        record["fold"] = int(outer[i])
        record["split_by_fold"] = {}
    for fold in range(5):
        development = indices[outer != fold]
        inner = balanced_folds(originals, development, 142 + 100 * fold, validation_only=True)
        for i, assignment in zip(development, inner, strict=True):
            originals[int(i)]["split_by_fold"][str(fold)] = "validation" if assignment == 0 else "train"
        for i in indices[outer == fold]:
            originals[int(i)]["split_by_fold"][str(fold)] = "outer_holdout"
    by_id = {record["id"]: record for record in originals}
    for row in models:
        original = by_id[row["original_id"]]
        for key in ("construct_id", "group", "fold", "split_by_fold"):
            row[key] = original[key]
        row["split"] = row["split_by_fold"]["0"]
    for record in originals:
        record["split"] = record["split_by_fold"]["0"]
    return audit


def split_counts(originals: list[dict], models: list[dict], source: str, fold: int, role: str) -> dict:
    selected = [r for r in originals if r["source"] == source and r["split_by_fold"][str(fold)] == role]
    expanded = [r for r in models if r["source"] == source and r["split_by_fold"][str(fold)] == role]
    return {
        "original_rows": len(selected),
        "original_rows_with_model_input": sum(r["has_model_input"] for r in selected),
        "positive": sum(r["label"] for r in selected),
        "negative": len(selected) - sum(r["label"] for r in selected),
        "groups": len({r["group"] for r in selected}),
        "true_points": sum(r["true_point"] for r in selected),
        "positive_true_points": sum(r["label"] for r in selected if r["true_point"]),
        "model_inputs": len(expanded),
        "derived_inputs": sum(not r["true_point"] for r in expanded),
        "model_positive": sum(r["label"] for r in expanded),
        "model_negative": len(expanded) - sum(r["label"] for r in expanded),
    }


def validate_and_summarize(originals: list[dict], models: list[dict], audit: dict) -> dict:
    if len({r["id"] for r in originals}) != len(originals) or len({r["id"] for r in models}) != len(models):
        raise ValueError("Duplicate full-data record identifier")
    counts = {}
    for fold in range(5):
        counts[str(fold)] = {}
        for source in ("LLPSense", "RNAPSEC"):
            counts[str(fold)][source] = {}
            role_groups = {}
            for role in ("train", "validation", "outer_holdout"):
                counts[str(fold)][source][role] = split_counts(originals, models, source, fold, role)
                role_groups[role] = {
                    r["group"] for r in originals
                    if r["source"] == source and r["split_by_fold"][str(fold)] == role
                }
            for left in role_groups:
                for right in role_groups:
                    if left < right and role_groups[left] & role_groups[right]:
                        raise RuntimeError("Protected group crosses full-data splits")
            total = sum(counts[str(fold)][source][role]["model_inputs"] for role in role_groups)
            expected = sum(r["source"] == source for r in models)
            if total != expected:
                raise RuntimeError(f"Expanded coverage mismatch: {source} fold {fold}")
    audit["counts_by_fold"] = counts
    audit["unique_constructs_by_source"] = {
        source: len({r["construct_id"] for r in originals if r["source"] == source})
        for source in ("LLPSense", "RNAPSEC")
    }
    audit["shared_constructs"] = len(
        {r["construct_id"] for r in originals if r["source"] == "LLPSense"}
        & {r["construct_id"] for r in originals if r["source"] == "RNAPSEC"}
    )
    group_counts = Counter(r["group"] for r in originals)
    top = group_counts.most_common(3)
    audit["largest_group_observation_fraction"] = top[0][1] / len(originals)
    audit["top3_group_observation_fraction"] = sum(count for _, count in top) / len(originals)
    audit["top_groups"] = [{"group": group, "original_observations": count} for group, count in top]
    audit["mixed_label_groups"] = sum(
        len({r["label"] for r in originals if r["group"] == group}) > 1 for group in group_counts
    )
    return audit


def prepare(input_root: Path, out: Path, mmseqs: str) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    payloads, manifest = read_verified_sources(input_root)
    originals, models, audit = build_records_from_paths(input_root, payloads)
    audit.update(partition(originals, models, out, mmseqs))
    audit = validate_and_summarize(originals, models, audit)
    original_path = out / "original_records.jsonl"
    model_path = out / "model_inputs.jsonl"
    with original_path.open("x") as stream:
        for record in originals:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    with model_path.open("x") as stream:
        for record in models:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    audit.update({
        "scope": "complete_author_binary_b0_20261202",
        "source_manifest_sha256": sha(payloads["manifest.json"]),
        "source_code_sha256": sha(Path(__file__).read_bytes()),
        "original_records_sha256": sha(original_path.read_bytes()),
        "model_inputs_sha256": sha(model_path.read_bytes()),
        "outer_folds": 5,
        "engineering_outer_fold": 0,
        "outer_holdout_scored": 0,
        "author_repositories": {key: manifest[key]["repository"] for key in ("LLPSense", "RNAPSEC")},
    })
    (out / "data_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    return audit


def read_fold(data: Path, source: str, outer_fold: int) -> tuple[list[dict], list[dict], dict]:
    audit = json.loads((data / "data_audit.json").read_text())
    original_path = data / "original_records.jsonl"
    model_path = data / "model_inputs.jsonl"
    if (
        audit["scope"] != "complete_author_binary_b0_20261202"
        or audit["original_records_sha256"] != sha(original_path.read_bytes())
        or audit["model_inputs_sha256"] != sha(model_path.read_bytes())
    ):
        raise ValueError("Full-data files do not match the audited hashes")
    originals = [json.loads(line) for line in original_path.read_text().splitlines()]
    models = [json.loads(line) for line in model_path.read_text().splitlines()]
    selected = [
        row for row in models
        if row["source"] == source and row["split_by_fold"][str(outer_fold)] in ("train", "validation")
    ]
    return originals, selected, audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mmseqs", required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.input, args.out, args.mmseqs), ensure_ascii=False))


if __name__ == "__main__":
    main()
