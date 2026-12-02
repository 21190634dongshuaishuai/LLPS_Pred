#!/usr/bin/env python3
"""重建 BERTiG 风格数据；公开信息不足的标签保持待核验。仅使用标准库。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import posixpath
import random
import re
import statistics
import sys
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/bertig_rebuild_20261109"
AA = set("ACDEFGHIKLMNPQRSTVWYBXZOU")
PRIORITY = {"PhaSePro": 0, "LLPSDB": 1, "FuzDrop": 2, "OpenCell": 3}
TRACKS = ("curated-disorder-priority", "prediction-disorder-alphafold",
          "prediction-disorder-mobidb_lite")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def xlsx_tables(data: bytes) -> dict[str, list[list[str]]]:
    """读取 OOXML 的值，保留空列；不依赖文件扩展名或 Excel 安装。"""
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    rel_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            strings = ["".join(si.itertext()) for si in
                       ET.fromstring(z.read("xl/sharedStrings.xml")).findall("s:si", ns)]
        rels = {r.get("Id"): r.get("Target") for r in
                ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
        result = {}
        for sheet in ET.fromstring(z.read("xl/workbook.xml")).findall("s:sheets/s:sheet", ns):
            target = rels[sheet.get("{" + rel_ns + "}id")]
            name = target.lstrip("/") if target.startswith("/") else posixpath.normpath("xl/" + target)
            rows = []
            for row in ET.fromstring(z.read(name)).findall("s:sheetData/s:row", ns):
                values = []
                for cell in row.findall("s:c", ns):
                    letters = re.match(r"[A-Z]+", cell.get("r", "")).group()
                    col = 0
                    for letter in letters:
                        col = col * 26 + ord(letter) - 64
                    while len(values) < col:
                        values.append("")
                    v = cell.find("s:v", ns)
                    value = v.text or "" if v is not None else ""
                    if cell.get("t") == "s":
                        value = strings[int(value)]
                    elif cell.get("t") == "inlineStr":
                        inline = cell.find("s:is", ns)
                        value = "".join(inline.itertext()) if inline is not None else ""
                    values[col - 1] = value
                rows.append(values)
            result[sheet.get("name")] = rows
        return result


def table_dicts(rows: list[list[str]]) -> list[dict[str, str]]:
    if not rows:
        return []
    names = [s.strip() for s in rows[0]]
    return [{key: row[i] if i < len(row) else "" for i, key in enumerate(names) if key}
            for row in rows[1:] if any(row)]


def fasta_records(text: str) -> list[tuple[str, str]]:
    if text.strip().upper() in {"", "-", "NA", "N/A", "NONE", "NULL", "UNKNOWN"}:
        return []
    records = []
    header, parts = "", []
    for line in text.replace(";", "\n").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if parts:
                records.append((header, "".join(parts).upper()))
            header, parts = line[1:], []
        else:
            parts.append(re.sub(r"\s+", "", line))
    if parts:
        records.append((header, "".join(parts).upper()))
    return records


def accession(header: str) -> str:
    match = re.search(r"(?:sp|tr)\|([^|]+)\|", header)
    return match.group(1) if match else ""


def make_row(source: str, record_id: str, sequence: str, label: int | str,
             acc: str = "", **metadata) -> dict:
    row = {"source": source, "source_record_id": record_id, "accession": acc,
           "sequence": sequence, "length": len(sequence), "label": label,
           "decision": "include", "reason": "", "is_mutant": False,
           "sequence_role": "reference_protein", **metadata}
    if not sequence or set(sequence) - AA:
        row.update(decision="exclude", reason="missing_or_non_protein_sequence")
    row["sequence_sha256"] = sha(sequence.encode()) if sequence else ""
    return row


def requires_dna(partners: str) -> bool:
    return any(re.search(r"\bDNA\b.*\bstrictly required\b", part, re.I)
               and not re.search(r"\bnot\s+strictly required\b", part, re.I)
               for part in partners.splitlines())


def phasepro_rows(raw: Path) -> list[dict]:
    rows = []
    for acc, entry in json.loads((raw / "phasepro_snapshot.json").read_text()).items():
        # BERTiG 的文字规则：自主或核酸依赖。RNA 用显式旗标；DNA 用明确 required 描述。
        dna_required = requires_dna(entry.get("partners", ""))
        eligible = entry.get("partner_dep") == "N" or entry.get("rna_dep") == "Y" or dna_required
        row = make_row("PhaSePro", acc, entry.get("sequence", "").upper(), 1, acc,
                       label_basis="curated_LLPS_driver", name=entry.get("common_name", ""),
                       partner_dep=entry.get("partner_dep", ""), rna_dep=entry.get("rna_dep", ""),
                       dna_required=dna_required, in_vivo=entry.get("in_vivo", ""),
                       in_vitro=entry.get("in_vitro", ""), pmids=entry.get("pmids", ""))
        if row["decision"] == "include" and not eligible:
            row.update(decision="exclude", reason="protein_partner_dependency_or_unclear_nucleic_acid_requirement")
        rows.append(row)
    return rows


def llpsdb_rows(raw: Path) -> list[dict]:
    with zipfile.ZipFile(raw / "llpsdb_phase_separation.zip") as z:
        path = next(n for n in z.namelist() if n.endswith("/LLPS.xls"))
        tables = xlsx_tables(z.read(path))
    rows = []
    for event in table_dicts(next(iter(tables.values()))):
        parsed = fasta_records(event.get("Sequence", ""))
        seq = parsed[0][1] if len(parsed) == 1 else ""
        header = parsed[0][0] if len(parsed) == 1 else ""
        mutation = event.get("Mutation", "").strip()
        row = make_row("LLPSDB", event["PSID"], seq, 1, accession(header),
                       label_basis="single_component_LLPS_with_related_in_vivo_evidence",
                       sequence_role="experimental_construct", parent_id=event.get("Protein ID", ""),
                       sequence_header=header,
                       entry_id=event.get("Entry ID", ""), name=event.get("Protein name", ""),
                       components=event.get("Components type", ""),
                       in_vivo=event.get("In vivo/In cell", ""),
                       is_mutant=mutation not in {"", "-", "N/A", "No"}, mutation=mutation,
                       fusion=event.get("Fusion", ""), ptm=event.get("PTM", ""),
                       pmids=event.get("PMID", ""))
        if row["decision"] == "include":
            if event.get("Components type", "").strip().lower() != "protein(1)":
                row.update(decision="exclude", reason="not_one_component_system")
            elif event.get("Phase separation", "").strip().lower() != "yes":
                row.update(decision="exclude", reason="no_positive_LLPS_observation")
            elif event.get("In vivo/In cell", "").strip().lower() != "yes":
                row.update(decision="exclude", reason="no_related_in_vivo_or_in_cell_evidence")
        rows.append(row)
    return rows


def fuzdrop_rows(raw: Path, entries: dict[str, dict], queried: set[str]) -> list[dict]:
    path = raw / "fuzdrop/fuzdrop_accession_labels.tsv"
    if not path.exists():
        return []
    audit_path = raw / "fuzdrop/fuzdrop_input_audit.json"
    audit = json.loads(audit_path.read_text())
    if sha(path.read_bytes()) != audit["export_sha256"]:
        raise ValueError("FuzDrop export differs from its validated source receipt")
    verified = {}
    for item in audit["files"]:
        if Path(item["name"]).name != item["name"]:
            raise ValueError("FuzDrop source filename must not contain a path")
        data = (raw / "fuzdrop" / item["name"]).read_bytes()
        if sha(data) != item["sha256"] or hashlib.md5(data).hexdigest() != item["md5"]:
            raise ValueError("FuzDrop raw file differs from the PMC receipt")
        verified[item["name"]] = item["md5"]
    rows = []
    with path.open(encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter="\t")
        required = {"accession", "label", "sheet", "row", "source_file", "source_md5"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError("Unexpected FuzDrop source table schema")
        for source in reader:
            if verified.get(source["source_file"]) != source["source_md5"]:
                raise ValueError("FuzDrop row does not reference a validated source file")
            acc, label = source["accession"].strip(), int(source["label"])
            if label not in (0, 1) or not acc:
                raise ValueError("FuzDrop record lacks an explicit accession/binary label")
            supplied = source.get("sequence", "").strip()
            sequence = supplied or entries.get(acc, {}).get("sequence", "")
            row = make_row("FuzDrop", source["sheet"] + ":" + source["row"], sequence, label, acc,
                           label_basis="published_LLPS_driver" if label else "published_nsLLPS_background",
                           sequence_role="published_sequence" if supplied else "current_MobiDB_reference_for_published_ID",
                           accession_raw=source.get("accession_raw", acc),
                           alternate_accessions=source.get("alternate_accessions", ""),
                           organism=source.get("organism", ""), published_length=source.get("length", ""),
                           source_file=source["source_file"], source_md5=source["source_md5"],
                           source_url=source.get("source_url", ""))
            if not sequence:
                row.update(decision="pending", reason="sequence_lookup_required" if acc not in queried
                           else "published_accession_not_in_current_mobidb")
            rows.append(row)
    return rows


def merge_rows(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        if row["decision"] == "include":
            groups[row["sequence"]].append(row)
    merged = []
    for sequence, evidence in groups.items():
        evidence.sort(key=lambda r: (PRIORITY[r["source"]], -int(r["label"]), r["source_record_id"]))
        row = dict(evidence[0])
        row["all_evidence"] = [{"source": r["source"], "id": r["source_record_id"],
                                "label": r["label"], "accession": r["accession"],
                                "parent_id": r.get("parent_id", "")} for r in evidence]
        row["accessions"] = sorted({r["accession"] for r in evidence if r["accession"]})
        row["is_mutant"] = any(r.get("is_mutant", False) for r in evidence)
        row["label_conflict"] = len({r["label"] for r in evidence}) > 1
        merged.append(row)
    return sorted(merged, key=lambda r: r["sequence_sha256"])


def write_tsv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def cached_mobidb(raw: Path) -> tuple[dict[str, dict], set[str]]:
    entries, queried = {}, set()
    for path in sorted((raw / "mobidb").glob("*.json")):
        receipt = json.loads(path.read_text())
        requested = set(receipt["requested"])
        queried.update(requested)
        for entry in receipt["response"]["data"]:
            if entry["acc"] not in requested:
                raise ValueError("Unexpected accession in " + str(path))
            if entry["acc"] in entries and entries[entry["acc"]] != entry:
                raise ValueError("Conflicting frozen MobiDB responses for " + entry["acc"])
            entries[entry["acc"]] = entry
    return entries, queried


def track_fraction(track: dict | None, length: int, start: int, end: int) -> float | None:
    if not track:
        return None
    if start == 1 and end == length and track.get("content_fraction") is not None:
        value = float(track["content_fraction"])
        if not 0 <= value <= 1:
            raise ValueError("Annotation fraction outside [0, 1]")
        return value
    if "regions" not in track:
        return None
    clipped = []
    for first, last in track["regions"]:
        if not 1 <= first <= last <= length:
            raise ValueError("Invalid MobiDB region coordinates")
        lo, hi = max(first, start), min(last, end)
        if lo <= hi:
            clipped.append((lo, hi))
    merged = []
    for lo, hi in sorted(clipped):
        if merged and lo <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    return sum(hi - lo + 1 for lo, hi in merged) / (end - start + 1)


def disorder_score(row: dict, entries: dict[str, dict], queried: set[str]) -> dict:
    sequence = row["sequence"]
    seen_entry, mismatch = False, False
    for acc in row["accessions"]:
        if acc not in entries:
            continue
        seen_entry = True
        entry = entries[acc]
        reference = entry.get("sequence", "")
        if not reference:
            continue
        length = len(reference)
        if sequence == reference:
            start, end, scope = 1, length, "exact_full_sequence"
        else:
            hint = re.search(r"residues=(\d+)-(\d+)", row.get("sequence_header", ""))
            if hint and reference[int(hint[1]) - 1:int(hint[2])] == sequence:
                start, end, scope = int(hint[1]), int(hint[2]), "exact_fragment_from_header"
            elif reference.count(sequence) == 1:
                start = reference.index(sequence) + 1
                end, scope = start + len(sequence) - 1, "unique_exact_fragment"
            else:
                mismatch = True
                continue
        values = {key: track_fraction(entry.get(key), length, start, end)
                  for key in (*TRACKS, "homology-domain-pfam")}
        chosen = next((key for key in TRACKS if values[key] is not None), "")
        domain = values["homology-domain-pfam"]
        if chosen:
            score = values[chosen]
        elif domain is not None:
            score, chosen = 1 - domain, "1-homology-domain-pfam"
        else:
            continue
        before_cap = score
        if domain is not None:
            score = min(score, 1 - domain)
        return {"disorder_fraction": score, "disorder_track": chosen,
                "disorder_before_pfam_cap": before_cap, "pfam_fraction": domain,
                "annotation_accession": acc, "annotation_scope": scope,
                "annotation_start": start, "annotation_end": end,
                "disorder_imputed": False, "annotation_status": "available"}
    # 论文仅对缺少 MobiDB 中对应序列的突变蛋白填 1.0；绝不把一般缺失当 0 或 1。
    if row.get("is_mutant"):
        all_queried = all(acc in queried for acc in row["accessions"])
        if all_queried:
            return {"disorder_fraction": 1.0, "disorder_track": "paper_mutant_default_1",
                    "annotation_scope": "imputed_not_experimental_disorder",
                    "disorder_imputed": True, "annotation_status": "available"}
    reason = "sequence_mismatch_or_ambiguous_fragment" if mismatch else (
        "no_usable_disorder_track" if seen_entry else "no_mobidb_record")
    if any(acc not in queried for acc in row["accessions"]):
        reason = "mobidb_request_pending"
    return {"disorder_fraction": "", "disorder_track": "", "disorder_imputed": False,
            "annotation_status": reason}


def assign_splits(rows: list[dict], seed: int = 42) -> None:
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[row["label"]].append(row)
    for label, members in sorted(groups.items()):
        members.sort(key=lambda x: x["sequence_sha256"])
        rng.shuffle(members)
        n_train, n_valid = round(len(members) * 0.64), round(len(members) * 0.16)
        for i, row in enumerate(members):
            row["split"] = "train" if i < n_train else ("validation" if i < n_train + n_valid else "test")
    if len({r["sequence"] for r in rows}) != len(rows):
        raise ValueError("Duplicate sequences across the dataset/splits")


def assign_parent_group_splits(rows: list[dict], seed: int = 42) -> None:
    """共享母蛋白及 isoform 不跨集合；不冒称序列同源簇隔离。"""
    parent = {}

    def find(key):
        parent.setdefault(key, key)
        if parent[key] != key:
            parent[key] = find(parent[key])
        return parent[key]

    keys_by_row = []
    for row in rows:
        keys = {"acc:" + acc.split("-")[0] for acc in row["accessions"]}
        keys.update("LLPSDB:" + e["parent_id"] for e in row["all_evidence"]
                    if e.get("parent_id") and e["source"] == "LLPSDB")
        if not keys:
            keys = {"sequence:" + row["sequence_sha256"]}
        keys = sorted(keys)
        for key in keys[1:]:
            parent[find(key)] = find(keys[0])
        keys_by_row.append(keys)
    grouped = defaultdict(list)
    for row, keys in zip(rows, keys_by_row):
        grouped[find(keys[0])].append(row)
    totals = Counter(r["label"] for r in rows)
    fractions = {"train": 0.64, "validation": 0.16, "test": 0.20}
    counts = {split: Counter() for split in fractions}
    groups = list(grouped.values())
    rng = random.Random(seed)
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)
    for members in groups:
        amount = Counter(r["label"] for r in members)
        def cost(split):
            fraction = fractions[split]
            return sum(((counts[split][label] + amount[label] - fraction * n) ** 2
                        - (counts[split][label] - fraction * n) ** 2) / max(fraction * n, 1)
                       for label, n in totals.items())
        chosen = min(fractions, key=cost)
        counts[chosen].update(amount)
        group_id = sha("\n".join(sorted(r["sequence_sha256"] for r in members)).encode())[:20]
        for row in members:
            row["paper_style_split"] = row["split"]
            row["split"] = chosen
            row["parent_group"] = group_id
    seen = defaultdict(set)
    for row, keys in zip(rows, keys_by_row):
        for key in keys:
            seen[key].add(row["split"])
    if any(len(splits) != 1 for splits in seen.values()):
        raise ValueError("A parent protein appears in more than one split")


def self_test() -> None:
    assert requires_dna("1) DNA (strictly required for LLPS)")
    assert not requires_dna("1) DNA with double strand breaks (not strictly required)")
    assert not requires_dna("1) RNA (strictly required)")
    assert fasta_records(">sp|P1|A\nA C D\n>second\nEFG") == [("sp|P1|A", "ACD"), ("second", "EFG")]
    records = [make_row("FuzDrop", "neg", "ACDE", 0),
               make_row("LLPSDB", "yes", "ACDE", 1),
               make_row("PhaSePro", "best", "ACDE", 1)]
    out = merge_rows(records)
    assert len(out) == 1 and out[0]["source"] == "PhaSePro" and out[0]["label"] == 1
    assert out[0]["label_conflict"] and len(out[0]["all_evidence"]) == 3
    assert make_row("LLPSDB", "invalid", "ACD?", 1)["decision"] == "exclude"
    records[2]["decision"] = "exclude"
    assert merge_rows(records)[0]["source"] == "LLPSDB"
    assert merge_rows([make_row("FuzDrop", "negative:1", "ACDE", 0),
                       make_row("FuzDrop", "positive:1", "ACDE", 1)])[0]["label"] == 1
    fake = {"P1": {"acc": "P1", "sequence": "ACDEFGHIKL",
                   "curated-disorder-priority": {"content_fraction": 0.8, "regions": [[1, 8]]},
                   "homology-domain-pfam": {"content_fraction": 0.5, "regions": [[6, 10]]}}}
    full = make_row("PhaSePro", "full", "ACDEFGHIKL", 1)
    full["accessions"] = ["P1"]
    assert disorder_score(full, fake, {"P1"})["disorder_fraction"] == 0.5
    fragment = dict(full, sequence="FGHI")
    assert disorder_score(fragment, fake, {"P1"})["disorder_fraction"] == 0.25
    assert disorder_score(full, {}, {"P1"})["disorder_fraction"] == ""
    assert disorder_score(dict(full, is_mutant=True), {}, {"P1"})["disorder_fraction"] == 1.0
    zero = {"content_fraction": 0.0, "regions": []}
    assert track_fraction(zero, 10, 1, 10) == 0.0
    assert track_fraction(None, 10, 1, 10) is None
    trial = [dict(make_row("LLPSDB", str(i), "ACD" + "EFGHIK"[:i + 1], i % 2),
                  accessions=["P1"] if i < 2 else ["P" + str(i)],
                  all_evidence=[]) for i in range(6)]
    assign_splits(trial)
    assign_parent_group_splits(trial)
    assert trial[0]["split"] == trial[1]["split"] and trial[0]["parent_group"] == trial[1]["parent_group"]
    print("self-test passed: FASTA, source priority, conflicts, missingness, fragment mapping, Pfam cap, mutant default")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--annotate", action="store_true", help="Apply cached MobiDB annotations and 5% filter")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    raw, out = args.data_dir / "raw", args.data_dir / "derived"
    out.mkdir(parents=True, exist_ok=True)
    for source in json.loads((raw / "source_inputs.json").read_text()):
        if Path(source["file"]).name != source["file"] or sha((raw / source["file"]).read_bytes()) != source["sha256"]:
            raise ValueError("Frozen input differs from source_inputs.json")
    entries, queried = cached_mobidb(raw)
    fuzdrop = fuzdrop_rows(raw, entries, queried)
    records = phasepro_rows(raw) + llpsdb_rows(raw) + fuzdrop
    merged = merge_rows(records)
    write_tsv(out / "source_rows.tsv", records)
    write_tsv(out / "candidates.tsv", merged)
    summary = {"schema": "bertig_style_three_source_v1", "status": "source_acquisition_in_progress",
               "paper_dataset_reproduced": False,
               "input_sha256": {str(p.relative_to(raw)): sha(p.read_bytes()) for p in
                                 [raw / "phasepro_snapshot.json", raw / "llpsdb_phase_separation.zip"] +
                                 ([raw / "fuzdrop/fuzdrop_accession_labels.tsv"] if fuzdrop else [])},
               "source_rows": dict(Counter(r["source"] for r in records)),
               "eligible_rows": dict(Counter(r["source"] for r in records if r["decision"] == "include")),
               "exclusions": dict(Counter(r["reason"] for r in records if r["decision"] == "exclude")),
               "pending_source_rows": dict(Counter(r["reason"] for r in records if r["decision"] == "pending")),
               "unique_candidates": len(merged),
               "selected_source": dict(Counter(r["source"] for r in merged)),
               "pending_sources": (["FuzDrop"] if not fuzdrop else []) + ["OpenCell_BERTiG_manual_labels"],
               "fuzdrop_published_label_counts": dict(Counter(r["label"] for r in fuzdrop)),
               "pending_sequence_lookups": sum(r["reason"] == "sequence_lookup_required" for r in records),
               "within_source_label_conflict_rule": "positive_over_background; all evidence retained",
               "sequence_label_conflicts": sum(r["label_conflict"] for r in merged),
               "disorder_filter_applied": False}
    if args.annotate:
        passed, pending, low = [], [], []
        for candidate in merged:
            row = {**candidate, **disorder_score(candidate, entries, queried)}
            if row["disorder_fraction"] == "":
                pending.append(row)
            elif row["disorder_fraction"] < 0.05:
                low.append(row)
            else:
                passed.append(row)
        two_classes = set(r["label"] for r in passed) == {0, 1}
        if two_classes:
            assign_splits(passed)
            assign_parent_group_splits(passed)
        write_tsv(out / "dataset.tsv", passed)
        write_tsv(out / "annotation_pending.tsv", pending)
        write_tsv(out / "below_disorder_threshold.tsv", low)
        with (out / "dataset.fasta").open("w") as f:
            for row in passed:
                f.write(f'>{row["sequence_sha256"]} label={row["label"]} source={row["source"]}\n{row["sequence"]}\n')
        summary.update(disorder_filter_applied=True, mobidb_queried_accessions=len(queried),
                       mobidb_returned_accessions=len(entries), final_sequences=len(passed),
                       label_counts=dict(Counter(r["label"] for r in passed)),
                       below_disorder_threshold=len(low), annotation_pending=len(pending),
                       annotation_pending_reasons=dict(Counter(r["annotation_status"] for r in pending)),
                       annotation_scopes=dict(Counter(r["annotation_scope"] for r in passed)),
                       final_selected_source=dict(Counter(r["source"] for r in passed)),
                       final_split_counts=dict(Counter(r.get("split", "unassigned") for r in passed)),
                       final_split_label_counts={split: dict(Counter(r["label"] for r in passed
                                                                    if r.get("split") == split))
                                                 for split in ("train", "validation", "test")},
                       imputed_mutants=sum(r["disorder_imputed"] for r in passed),
                       binary_training_ready=two_classes,
                       split_protocol="parent-group allocation targeting 64:16:20, seed 42; same parent/isoforms isolated, not cross-family homology isolation" if two_classes else "not assigned: one class only",
                       paper_style_split_protocol="stratified random 64:16:20, seed 42; separate reference column",
                       parent_group_count=len({r.get("parent_group") for r in passed}) if two_classes else 0)
        if two_classes and not summary["pending_sequence_lookups"] and not any(
                r["annotation_status"] == "mobidb_request_pending" for r in pending):
            summary["status"] = "reconstructed_three_source_core_ready_with_documented_exclusions"
        summary["core_sources"] = ["PhaSePro", "LLPSDB", "FuzDrop"]
        summary["opencell_core_included"] = False
        summary["lengths_by_label"] = {}
        for label in sorted({r["label"] for r in passed}):
            values = [r["length"] for r in passed if r["label"] == label]
            summary["lengths_by_label"][label] = {"min": min(values), "median": statistics.median(values),
                                                 "max": max(values), "mean": statistics.mean(values)}
        if len(passed) + len(low) + len(pending) != len(merged):
            raise ValueError("Filtering counts do not reconcile")
        cache_files = sorted((raw / "mobidb").glob("*.json"))
        fingerprint = "\n".join(f"{p.name}:{sha(p.read_bytes())}" for p in cache_files)
        summary["mobidb_cache_sha256"] = sha(fingerprint.encode())
        summary["mobidb_cached_batches"] = len(cache_files)
        summary["dataset_tsv_sha256"] = sha((out / "dataset.tsv").read_bytes())
        summary["dataset_fasta_sha256"] = sha((out / "dataset.fasta").read_bytes())
    summary["rebuild_script_sha256"] = sha(Path(__file__).read_bytes())
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
