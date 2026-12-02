"""Cache frozen ProtT5 residue features for one full-data development fold."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import transformers
from transformers import T5EncoderModel, T5Tokenizer

from b0_data import AMINO_ACIDS
from b0_full_data import read_fold
from rebuild_bertig import sha

VERIFIED_WEIGHT_SHA256 = "7f51ba885541c7dc569d46b796af57cc7a2ba7945107dced4f19d1b5ec091157"


def weight_digest(weight: Path) -> str:
    digest = hashlib.sha256()
    with weight.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def embed(data: Path, source: str, outer_fold: int, model_dir: Path, out: Path) -> dict:
    start = time.monotonic()
    originals, rows, audit = read_fold(data, source, outer_fold)
    if audit["outer_holdout_scored"] != 0:
        raise ValueError("Audit unexpectedly permits outer-holdout scoring")
    construct_sequences = {
        record["construct_id"]: record["sequence"]
        for record in originals if record["source"] == source
    }
    used_ids = {row["construct_id"] for row in rows}
    seqs = {name: construct_sequences[name] for name in sorted(used_ids)}
    if not seqs or not torch.cuda.is_available():
        raise ValueError("The model requires development constructs and a CUDA device")
    model_weights = weight_digest(model_dir / "pytorch_model.bin")
    if model_weights != VERIFIED_WEIGHT_SHA256:
        raise ValueError("The local ProtT5 weights do not match the verified snapshot")
    out.mkdir(parents=True, exist_ok=False)
    residues = out / "residue"
    residues.mkdir()
    tokenizer = T5Tokenizer.from_pretrained(str(model_dir), local_files_only=True, do_lower_case=False)
    model, info = T5EncoderModel.from_pretrained(
        str(model_dir), local_files_only=True, torch_dtype=torch.float16,
        use_safetensors=False, output_loading_info=True,
    )
    if any(info[k] for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete ProtT5 checkpoint: {info}")
    model = model.requires_grad_(False).eval().to("cuda")
    torch.cuda.reset_peak_memory_stats()
    ordered = sorted(seqs, key=lambda name: (len(seqs[name]), name))
    rows_by_id = []
    limit = 8
    cursor = 0
    while cursor < len(ordered):
        take = min(limit, len(ordered) - cursor)
        while take > 1 and take * (len(seqs[ordered[cursor + take - 1]]) + 1) > 4096:
            take -= 1
        names = ordered[cursor:cursor + take]
        batch = tokenizer(
            [" ".join(seqs[name]) for name in names], add_special_tokens=True, padding=True,
            truncation=False, return_special_tokens_mask=True, return_tensors="pt",
        )
        residue_mask = batch["attention_mask"].bool() & ~batch["special_tokens_mask"].bool()
        if residue_mask.sum(1).tolist() != [len(seqs[name]) for name in names]:
            raise ValueError("ProtT5 tokens do not align with original sequence positions")
        if torch.any(batch["input_ids"][residue_mask] == tokenizer.unk_token_id):
            raise ValueError("Unsupported residue token in normalized construct")
        with torch.inference_mode():
            values = model(
                input_ids=batch["input_ids"].cuda(), attention_mask=batch["attention_mask"].cuda()
            ).last_hidden_state.cpu()
        for name, hidden, positive in zip(names, values, residue_mask, strict=True):
            features = hidden[positive].numpy()
            if features.shape != (len(seqs[name]), 1024) or not np.isfinite(features).all():
                raise ValueError(f"Invalid masked residue features: {name}")
            np.save(residues / f"{name}.npy", features, allow_pickle=False)
            counts = np.array([seqs[name].count(aa) / len(seqs[name]) for aa in AMINO_ACIDS], np.float32)
            rows_by_id.append(np.concatenate([features.mean(axis=0, dtype=np.float32), counts]))
        cursor += take
        if cursor == len(ordered) or cursor - take == 0 or cursor // 100 != (cursor - take) // 100:
            print(f"{source} encoded {cursor}/{len(ordered)} constructs", flush=True)
    feature_path = out / "pooled.npz"
    np.savez(feature_path, construct_ids=ordered, features=np.stack(rows_by_id))
    summary = {
        "source": source,
        "outer_fold": outer_fold,
        "original_records_sha256": audit["original_records_sha256"],
        "model_inputs_sha256": audit["model_inputs_sha256"],
        "model_revision": model_dir.name,
        "weights_sha256": model_weights,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "source_code_sha256": sha(Path(__file__).read_bytes()),
        "model_input_sha256": {name: sha(seqs[name].encode()) for name in ordered},
        "constructs": len(ordered),
        "residue_count": sum(map(len, seqs.values())),
        "max_length": max(map(len, seqs.values())),
        "pooled_sha256": sha(feature_path.read_bytes()),
        "peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
        "seconds": round(time.monotonic() - start, 2),
        "outer_holdout_embedded": 0,
    }
    (out / "embedding_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return {key: value for key, value in summary.items() if key != "model_input_sha256"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--source", choices=("LLPSense", "RNAPSEC"), required=True)
    parser.add_argument("--outer-fold", type=int, default=0)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(embed(args.data, args.source, args.outer_fold, args.model, args.out)))


if __name__ == "__main__":
    main()
