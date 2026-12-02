"""Extract Author-LLPSense ProtT5 features with the author's EOS-inclusive pooling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time

import numpy as np
import torch
import transformers
from transformers import T5EncoderModel, T5Tokenizer

from b0_full_data import read_fold
from b0_full_embed import VERIFIED_WEIGHT_SHA256, weight_digest
from rebuild_bertig import sha

AUTHOR_COMMIT = "deddce28b2895c23cf564fbe7f8de53a2a679b58"


def author_mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Match LLPSense preprocess/embedding/t5.py, including EOS and excluding padding."""
    masked = hidden * attention_mask[..., None]
    return masked.sum(dim=1) / attention_mask.sum(dim=1, keepdim=True)


def embed(data: Path, model_dir: Path, out: Path) -> dict:
    start = time.monotonic()
    originals, rows, audit = read_fold(data, "LLPSense", 0)
    used = {row["construct_id"] for row in rows}
    sequences = {
        row["construct_id"]: re.sub(r"[UZOB]", "X", row["sequence"])
        for row in originals if row["source"] == "LLPSense" and row["construct_id"] in used
    }
    if set(sequences) != used or not torch.cuda.is_available():
        raise ValueError("Author embedding requires exact development constructs and CUDA")
    if weight_digest(model_dir / "pytorch_model.bin") != VERIFIED_WEIGHT_SHA256:
        raise ValueError("ProtT5 weight hash differs from the verified snapshot")
    out.mkdir(parents=True, exist_ok=False)
    tokenizer = T5Tokenizer.from_pretrained(str(model_dir), local_files_only=True, do_lower_case=False)
    model = T5EncoderModel.from_pretrained(str(model_dir), local_files_only=True, use_safetensors=False).cuda()
    model.requires_grad_(False).eval()
    ordered = sorted(sequences, key=lambda name: (len(sequences[name]), name))
    result = []
    for cursor, name in enumerate(ordered):
        encoded = tokenizer(
            " ".join(sequences[name]), add_special_tokens=True, padding=False, return_tensors="pt"
        )
        attention = encoded["attention_mask"].cuda()
        if int(attention.sum()) != len(sequences[name]) + 1:
            raise ValueError("Author attention mask must include residues and EOS")
        with torch.no_grad():
            hidden = model(input_ids=encoded["input_ids"].cuda(), attention_mask=attention).last_hidden_state
            pooled = author_mean_pool(hidden, attention)[0].cpu().numpy()
        if pooled.shape != (1024,) or not np.isfinite(pooled).all():
            raise ValueError("Invalid author-pooled feature")
        result.append(pooled)
        if cursor == 0 or (cursor + 1) % 50 == 0 or cursor + 1 == len(ordered):
            print(f"Author-LLPSense encoded {cursor + 1}/{len(ordered)}", flush=True)
    feature_path = out / "author_prott5_eos_mean.npz"
    np.savez(feature_path, construct_ids=ordered, features=np.stack(result))
    summary = {
        "source": "Author-LLPSense",
        "author_commit": AUTHOR_COMMIT,
        "pooling": "sum(last_hidden_state * attention_mask) / sum(attention_mask); EOS included; padding excluded",
        "original_records_sha256": audit["original_records_sha256"],
        "model_inputs_sha256": audit["model_inputs_sha256"],
        "weights_sha256": VERIFIED_WEIGHT_SHA256,
        "constructs": len(ordered),
        "feature_width": 1024,
        "feature_sha256": sha(feature_path.read_bytes()),
        "model_input_sha256": {name: sha(sequences[name].encode()) for name in ordered},
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "source_code_sha256": sha(Path(__file__).read_bytes()),
        "outer_holdout_embedded": 0,
        "seconds": round(time.monotonic() - start, 2),
    }
    (out / "embedding_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return {key: value for key, value in summary.items() if key != "model_input_sha256"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(embed(args.data, args.model, args.out)))


if __name__ == "__main__":
    main()
