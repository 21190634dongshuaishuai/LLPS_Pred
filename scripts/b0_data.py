"""Prepare and audit the source-attributed B0 pipeline-check cohort."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path
import re
import subprocess
from random import Random
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from llpsense_range_sampling import sample_axis, sample_product
from rebuild_bertig import accession, fasta_records, sha, table_dicts, xlsx_tables

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWYX"
BASES = "ACGU"
REFERENCE_TAXA = frozenset({
    "9606", "10090", "10116", "9598", "9913", "6239", "7227", "7955", "8355",
    "3702", "3055", "346249", "559292", "284811", "284812", "4896", "4932",
})
REFERENCE_RNA_SOURCES = frozenset({
    "homo sapiens", "mus musculus", "caenorhabditis elegans",
    "saccharomyces cerevisiae", "schizosaccharomyces pombe",
    "ashbya gossypii", "photinus pyralis",
})
LLPSENSE_FIELDS = (
    "Conc", "pH", "temp", "MgCl2", "NaCl", "KCl", "PEG300-1k", "PEG3k-6k",
    "PEG8k-20k", "Ficoll", "Dextran -40", "Dextran 70-", "Glycerol",
)
SAMPLING_TAGS = ("conc", "ph", "temp", "mgcl2", "nacl", "kcl", *("cagent",) * 6, "glyc")
RNAPSEC_FIELDS = ("protein_conc_log", "rna_conc_log", "pH", "temp", "ionic_strength")
NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)"
Quantity = tuple[str, float | None, float | None]


def condition_quantity(text: str, field: str) -> Quantity | None:
    value = text.strip()
    if not value or (field == "temp" and value == "RT"):
        return None
    if re.fullmatch(NUMBER, value):
        x = float(value)
        return "scalar", x, x
    if re.fullmatch(rf"-{NUMBER}", value):
        return "upper_bound", None, float(value[1:])
    if re.fullmatch(rf"{NUMBER}-", value):
        return "lower_bound", float(value[:-1]), None
    if re.fullmatch(rf"{NUMBER}\s*[-~–]\s*{NUMBER}", value):
        lo, hi = map(float, re.split(r"[-~–]", value))
        if lo <= hi:
            return "interval", lo, hi
    raise ValueError(f"Invalid LLPSense condition {field}: {text!r}")


def read_rnapsec_conditions(row: dict[str, str]) -> list[float]:
    data = [float(row[field]) for field in RNAPSEC_FIELDS]
    if not all(math.isfinite(x) for x in data) or data[-1] < 0:
        raise ValueError("Invalid RNAPSEC condition")
    return data


def expand_conditions(source: str, values: list[Any], seed: int) -> list[list[float | None]]:
    if source == "RNAPSEC":
        *prescaled, ionic_strength_molar = values
        # Physical reference for ionic strength is 1 mM. The two released
        # log10(µM) concentrations enter directly.
        return [[*prescaled, math.log1p(1000.0 * ionic_strength_molar)]]
    if source != "LLPSense":
        raise ValueError(f"Unknown source: {source}")
    axes: list[list[float | None]] = []
    room_temperature = float(values[2] == "RT")
    for index, (field, tag, value) in enumerate(zip(LLPSENSE_FIELDS, SAMPLING_TAGS, values, strict=True)):
        quantity = condition_quantity(str(value), field)
        samples = sample_axis(tag, quantity)
        if not samples and quantity is not None and quantity[0] == "upper_bound":
            # A finite upper-bound interval can be narrower than the author grid step.
            hi = quantity[2]
            if hi is None:
                raise ValueError(f"Missing upper endpoint: {field}")
            samples = [hi / 10]
        if not samples or any(x is not None and x < 0 for x in samples):
            raise ValueError(f"The candidate grid is empty or outside the supported domain: {field} {value!r}")
        if index in (0, 3, 4, 5):
            samples = [None if x is None else math.log1p(x) for x in samples]
        axes.append(samples)
    return [[*point, room_temperature] for point in sample_product(axes, Random(seed))]


def protein_record(cell: str) -> tuple[str, str, str] | None:
    text = cell.strip()
    if text.startswith(("sp|", "tr|")):
        text = ">" + text
    records = fasta_records(text)
    if len(records) != 1:
        return None
    header, body = records[0]
    taxon = re.search(r"\bOX=(\d+)", header)
    parent = accession(header).split("-")[0]
    if (
        not taxon or taxon[1] not in REFERENCE_TAXA or not parent or not body
        or set(body) - set(AMINO_ACIDS + "BZOUJ")
        or re.search(r"\b(?:virus|viral|coronavirus|virion|lentiviral)\b", header, re.I)
    ):
        return None
    encoded_body = "".join(aa if aa in AMINO_ACIDS else "X" for aa in body)
    return encoded_body, parent, taxon[1]


def read_sources(root: Path) -> tuple[list[dict], dict]:
    manifest_bytes = (root / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)

    def verified(name: str) -> bytes:
        payload = (root / name).read_bytes()
        if sha(payload) != manifest["artifacts"][name]["sha256"]:
            raise ValueError(f"Raw source hash differs: {name}")
        return payload

    def csv_rows(name: str) -> list[dict[str, str]]:
        return list(csv.DictReader(io.StringIO(verified(name).decode("utf-8-sig"))))

    records: list[dict] = []
    complete_counts: dict[str, Counter] = {"LLPSense": Counter(), "RNAPSEC": Counter()}
    skipped: dict[str, Counter] = {"LLPSense": Counter(), "RNAPSEC": Counter()}
    table = xlsx_tables(verified("LLPSense/Dataset_LLPSense.xlsx"))["Sheet1"]
    for i, row in enumerate(table_dicts(table), 2):
        values = [row[field] for field in LLPSENSE_FIELDS]
        quantities = [condition_quantity(v, f) for f, v in zip(LLPSENSE_FIELDS, values, strict=True)]
        is_point = all(q is None or q[0] == "scalar" for q in quantities)
        label = int(row["label"])
        complete_counts["LLPSense"]["rows"] += 1
        complete_counts["LLPSense"]["true_points"] += is_point
        complete_counts["LLPSense"][f"label_{label}"] += 1
        protein = protein_record(row["Sequence"])
        if protein is None:
            skipped["LLPSense"]["outside_attributed_protein_pilot"] += 1
            continue
        sequence, parent, taxon = protein
        records.append({
            "id": f"LLPSense_excel_{i:06}", "source": "LLPSense", "label": label,
            "true_point": is_point, "conditions": values, "sequence": sequence,
            "parent": parent, "taxon": taxon, "source_group": "LLPSense:" + row["cluster/group"],
        })

    matches = {x["rnapsec_all_col_idx"]: x for x in csv_rows("RNAPSEC/binary_851_source_rows.csv")}
    raw_table = xlsx_tables(verified("RNAPSEC/rnapsec.xlsx"))["Sheet2"]
    seen_indices: set[str] = set()
    for row in csv_rows("RNAPSEC/ml_rnapsec_aa_binary_851.csv"):
        idx = row["rnapsec_all_col_idx"]
        if idx in seen_indices:
            raise ValueError("Duplicate RNAPSEC source index")
        seen_indices.add(idx)
        mapping = matches[idx]
        if mapping["raw_excel_sheet"] != "Sheet2":
            raise ValueError("Unexpected RNAPSEC sheet mapping")
        raw = dict(zip(raw_table[0], raw_table[int(mapping["raw_excel_row"]) - 1]))
        label = int(float(row["mor_label"]))
        if raw["morphology_add"].strip().casefold() != {0: "solute", 1: "liquid"}[label]:
            raise ValueError(f"RNAPSEC source label mismatch: {mapping['source_record_id']}")
        complete_counts["RNAPSEC"]["rows"] += 1
        complete_counts["RNAPSEC"][f"label_{label}"] += 1
        protein = protein_record(row["protein_sequence"])
        if protein is None or protein_record(raw["protein_sequence"]) != protein:
            skipped["RNAPSEC"]["outside_attributed_protein_pilot"] += 1
            continue
        rna = "".join(row["rna_sequence"].split()).upper()
        raw_rna = "".join(raw["rna_sequence"].split()).upper()
        if not rna or set(rna) - set(BASES) or raw_rna != rna:
            skipped["RNAPSEC"]["unmatched_or_unresolved_rna_body"] += 1
            continue
        attributed_rna = raw["rnaphasep_source"].strip().casefold() in REFERENCE_RNA_SOURCES
        simple_polymer = raw["rnaphasep_rna_classification"].casefold() == "poly rna" and len(set(rna)) == 1
        name_and_source = f"{raw['rnaphasep_rnas']} {raw['rnaphasep_source']}"
        if not (attributed_rna or simple_polymer) or re.search(r"\b(?:virus|viral|coronavirus|virion)\b", name_and_source, re.I):
            skipped["RNAPSEC"]["outside_attributed_rna_pilot"] += 1
            continue
        sequence, parent, taxon = protein
        study = raw["pmidlink"].strip().rstrip("/")
        if not study:
            skipped["RNAPSEC"]["unresolved_study"] += 1
            continue
        records.append({
            "id": mapping["source_record_id"], "source": "RNAPSEC", "label": label,
            "true_point": True, "conditions": read_rnapsec_conditions(row), "sequence": sequence,
            "parent": parent, "taxon": taxon, "source_group": "RNAPSEC:" + study,
            "rna_composition": [rna.count(nt) / len(rna) for nt in BASES], "rna_length": len(rna),
        })
    if (seen_indices != matches.keys() or complete_counts["LLPSense"]["rows"] != 3081
            or complete_counts["LLPSense"]["true_points"] != 1141 or complete_counts["RNAPSEC"]["rows"] != 851):
        raise ValueError("Unexpected source coverage")
    if len(records) != len({row["id"] for row in records}):
        raise ValueError("Duplicate B0 observation IDs")
    return records, {"manifest_sha256": sha(manifest_bytes), "source_counts": complete_counts, "skipped": skipped}


def group_sequences(records: list[dict], mmseqs: str, work: Path) -> dict:
    unique = sorted({r["sequence"] for r in records})
    sequence_id = {seq: index for index, seq in enumerate(unique)}
    roots = list(range(len(unique)))

    def root(i: int) -> int:
        while roots[i] != i:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i

    def join(i: int, j: int) -> None:
        i, j = root(i), root(j)
        roots[max(i, j)] = min(i, j)

    keys: dict[tuple[str, str], int] = {}
    for record in records:
        idx = sequence_id[record["sequence"]]
        for kind in ("parent", "source_group"):
            key = kind, record[kind]
            join(keys.setdefault(key, idx), idx)
    fasta = work / "constructs.fasta"
    fasta.write_text("".join(f">s{i}\n{seq}\n" for i, seq in enumerate(unique)))
    hits = work / "similarity_hits.tsv"
    command = [
        mmseqs, "easy-search", str(fasta), str(fasta), str(hits), str(work / "search_tmp"),
        "--min-seq-id", "0.20", "-c", "0", "--alignment-mode", "3", "--cov-mode", "0",
        "-e", "0.001", "-s", "7.5", "--max-seqs", str(len(unique)), "--threads", "8",
        "--remove-tmp-files", "1", "--format-output", "query,target,fident,qcov,tcov,alnlen",
    ]
    with (work / "mmseqs.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
    edges: dict[str, set[tuple[int, int]]] = {"bilateral_20_90": set(), "local_90_90": set(), "exact_substring": set()}
    with hits.open() as handle:
        for q, t, ident, qcov, tcov, length in csv.reader(handle, delimiter="\t"):
            i, j = sorted((int(q[1:]), int(t[1:])))
            if i == j:
                continue
            identity, left, right = map(float, (ident, qcov, tcov))
            if min(left, right) >= 0.90 and identity >= 0.20:
                edges["bilateral_20_90"].add((i, j))
            short_coverage = left if len(unique[int(q[1:])]) <= len(unique[int(t[1:])]) else right
            if short_coverage >= 0.90 and identity >= 0.90 and int(length) >= 25:
                edges["local_90_90"].add((i, j))
    for i, j in combinations(range(len(unique)), 2):
        short, long = sorted((unique[i], unique[j]), key=len)
        if len(short) >= 25 and len(short) < len(long) and short in long:
            edges["exact_substring"].add((i, j))
    for pairs in edges.values():
        for i, j in pairs:
            join(i, j)
    for r in records:
        r["construct_id"] = "s" + str(sequence_id[r["sequence"]])
        r["group"] = "g" + str(root(sequence_id[r["sequence"]]))
    if any(root(i) != root(j) for pairs in edges.values() for i, j in pairs):
        raise RuntimeError("A protected similarity edge crosses groups")
    return {
        "constructs": len(unique), "groups": len({r["group"] for r in records}),
        "edges": {name: len(pairs) for name, pairs in edges.items()},
        "mmseqs_version": subprocess.check_output([mmseqs, "version"], text=True).strip(),
        "mmseqs_command": command,
    }


def balanced_folds(
    records: list[dict], indices: np.ndarray, seed_base: int, *, validation_only: bool = False,
    candidate_seeds: int = 24,
) -> np.ndarray:
    subset = [records[int(i)] for i in indices]
    strata = np.array([
        2 * (2 if r["source"] == "RNAPSEC" else int(not r["true_point"])) + r["label"]
        for r in subset
    ])
    groups = np.array([r["group"] for r in subset])
    sources = np.array([r["source"] for r in subset])
    group_targets = {source: len(set(groups[sources == source])) * 0.2 for source in set(sources)}
    totals = np.bincount(strata, minlength=6)
    required = []
    for positive, negative in ((0, 1), (4, 5)):
        present = [index for index in (positive, negative) if totals[index] > 0]
        if len(present) == 1:
            raise ValueError("A task lacks binary class coverage in the candidate data")
        required.extend(present)
    best_score = math.inf
    best = None
    for seed in range(seed_base, seed_base + candidate_seeds):
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = [held_out for _, held_out in splitter.split(strata, strata, groups)]
        # The inner scheme uses one validation fold and the entire remainder as train.
        candidates = [[fold] for fold in folds] if validation_only else [folds]
        for held_out_sets in candidates:
            candidate = np.ones(len(subset), dtype=int)
            score = 0.0
            for fold, held_out in enumerate(held_out_sets):
                counts = np.bincount(strata[held_out], minlength=6)
                score += 1000 * np.count_nonzero(
                    (counts[required] == 0) | (counts[required] == totals[required])
                )
                score += float(np.square(counts / np.maximum(totals, 1) - 0.2).sum())
                for source, target in group_targets.items():
                    actual = len(set(groups[held_out][sources[held_out] == source]))
                    score += 0.1 * ((actual - target) / max(target, 1.0)) ** 2
                candidate[held_out] = fold
            if score < best_score:
                best_score, best = score, candidate
    if best is None or best_score >= 1000:
        raise ValueError("No candidate group split has both classes in each task's evaluation-eligible rows")
    if len(set(zip(groups, best))) != len(set(groups)):
        raise RuntimeError("Fold assignment split a protected group")
    return best


def prepare(input_root: Path, out: Path, mmseqs: str) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    records, audit = read_sources(input_root)
    audit.update(group_sequences(records, mmseqs, out))
    idx = np.arange(len(records))
    outer = balanced_folds(records, idx, 42)
    development = idx[outer != 0]
    inner = balanced_folds(records, development, 142, validation_only=True)
    splits = {int(i): "validation" if fold == 0 else "train" for i, fold in zip(development, inner, strict=True)}
    for i, r in enumerate(records):
        r["fold"] = int(outer[i])
        r["split"] = splits.get(i, "outer_holdout")
    if len({(r["group"], r["split"]) for r in records}) != audit["groups"]:
        raise RuntimeError("Pilot partition split a protected group")
    with (out / "records.jsonl").open("x") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    audit["scope"] = "source_attributed_nonpathogen_pilot"
    audit["records_sha256"] = sha((out / "records.jsonl").read_bytes())
    audit["hits_sha256"] = sha((out / "similarity_hits.tsv").read_bytes())
    audit["source_code_sha256"] = sha(Path(__file__).read_bytes())
    audit["outer_fold"] = 0
    audit["counts"] = {}
    for source in ("LLPSense", "RNAPSEC"):
        audit["counts"][source] = {}
        for split in ("train", "validation", "outer_holdout"):
            rows = [r for r in records if r["source"] == source and r["split"] == split]
            points = [r for r in rows if r["true_point"]]
            audit["counts"][source][split] = {
                "rows": len(rows), "groups": len({r["group"] for r in rows}),
                "positive": sum(r["label"] for r in rows),
                "true_points": len(points), "positive_points": sum(r["label"] for r in points),
            }
    (out / "split_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    return audit


def read_development(data: Path, source: str) -> tuple[list[dict], dict]:
    audit = json.loads((data / "split_audit.json").read_text())
    payload = (data / "records.jsonl").read_bytes()
    if audit["scope"] != "source_attributed_nonpathogen_pilot" or sha(payload) != audit["records_sha256"]:
        raise ValueError("The audited pilot cohort and its data file do not match")
    rows = [json.loads(line) for line in payload.splitlines()]
    return [r for r in rows if r["source"] == source and (
        r["split"] == "train" or (r["split"] == "validation" and r["true_point"])
    )], audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mmseqs", required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.input, args.out, args.mmseqs), ensure_ascii=False))


if __name__ == "__main__":
    main()
