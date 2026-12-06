"""Shared deterministic runtime setup, device telemetry, and acceptance-split enforcement.

The seed-2026 acceptance split is the only permitted Train/Validation partition for the
B0 / B1-Global / B1 first-round comparison. Its fingerprint and class/group statistics
were fixed by the completed B0 final acceptance (Notion, Study-1 architecture page,
section 2.5.6) and are enforced here so no entry point can silently fall back to the
old outer-fold-0 split or a re-randomized partition.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path

import numpy as np
import torch

from b0_acceptance_split import apply_development_split
from rebuild_bertig import sha

# Fingerprint of development_split_seed2026.json as accepted for the final B0 run
# (cross-checked against b0_final_acceptance/dev2026_seed42/summary.json on the A100).
EXPECTED_SPLIT_SHA256 = "74d7d5a57b7c27a0c71428da41d326397ede57a3c941a4e36aa66f209bae8431"

# Exact statistics of the accepted split: (train, validation) roles within outer fold 0
# for LLPSense. "originals" counts unique original observations with model inputs.
EXPECTED_SPLIT_COUNTS = {
    "train_originals": 1981,
    "train_expanded_inputs": 31268,
    "validation_originals": 484,
    "validation_true_points": 180,
    "validation_expanded_inputs": 8362,
    "validation_groups": 33,
}

# Approximate constancy threshold for relation-readout diagnostics only; the raw std is
# always recorded alongside, and this threshold is not an acceptance criterion by itself.
READOUT_CONSTANT_STD_THRESHOLD = 1e-8


@dataclass(frozen=True)
class PreparedFold:
    """Verified observations and frozen features for a specific evaluation protocol."""

    originals: dict[str, dict]
    train: list[dict]
    validation: list[dict]
    embeddings: dict[str, np.ndarray]
    features_dir: Path
    audit: dict
    feature_summary: dict
    split_metadata: dict


def configure_deterministic_runtime(device: str) -> None:
    """Deterministic single-threaded execution for byte-stable acceptance replays.

    CPU keeps the historical B0 behaviour; CUDA additionally requires the cuBLAS
    workspace variable before the first cuBLAS call for deterministic algorithms.
    """
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be 'cpu' or 'cuda'")
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def device_info(device: str) -> dict:
    """Environment fingerprint recorded in every summary for reproducibility audits."""
    info = {
        "device": device,
        "torch": str(torch.__version__),
        "cuda_available": torch.cuda.is_available(),
    }
    if device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but torch.cuda.is_available() is False")
        info.update({
            "cuda_version": torch.version.cuda,
            "cudnn_version": str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None,
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
            "deterministic_algorithms": True,
        })
    return info


def reset_peak_memory(device: str) -> None:
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()


def peak_memory_mib(device: str) -> float | None:
    """Peak CUDA memory in MiB since the last reset; None on CPU."""
    if device == "cuda":
        return round(torch.cuda.max_memory_allocated() / 1024**2, 2)
    return None


def load_verified_split(split_path: Path, rows: list[dict], audit: dict,
                        outer_fold: int, source: str,
                        cohort_path: Path | None = None) -> tuple[list[dict], list[dict], dict]:
    """Load the acceptance split with fingerprint and statistics enforcement.

    Verifies, in order: file SHA-256 equals the accepted fingerprint; the mapping
    matches the audited data hashes (apply_development_split); the resulting Train /
    Validation statistics equal the accepted counts. Any mismatch stops the run.
    """
    fingerprint = sha(split_path.read_bytes())
    if fingerprint != EXPECTED_SPLIT_SHA256:
        raise ValueError(
            f"Acceptance split fingerprint mismatch: {fingerprint} != {EXPECTED_SPLIT_SHA256}; "
            "the first-round comparison must reuse the accepted seed-2026 development split"
        )
    mapping = json.loads(split_path.read_text())
    mapping["file_sha256"] = fingerprint
    train_rows, validation_rows, metadata = apply_development_split(rows, mapping, audit, outer_fold, source)
    statistics = verify_acceptance_statistics(train_rows, validation_rows)
    metadata["accepted_split_statistics"] = statistics
    metadata["expected_split_sha256"] = EXPECTED_SPLIT_SHA256
    if cohort_path is not None:
        train_rows, validation_rows, cohort_metadata = load_development_cohort(
            cohort_path, train_rows, validation_rows, audit, fingerprint,
        )
        metadata.update(cohort_metadata)
    return train_rows, validation_rows, metadata


def load_development_cohort(path: Path, train: list[dict], validation: list[dict],
                            audit: dict, split_fingerprint: str) -> tuple[list[dict], list[dict], dict]:
    """Match an audited cohort to its original development roles and measured validation points."""
    payload = path.read_bytes()
    cohort = json.loads(payload)
    expected = {
        "schema": "verified_development_cohort_v1",
        "original_records_sha256": audit["original_records_sha256"],
        "model_inputs_sha256": audit["model_inputs_sha256"],
        "development_split_sha256": split_fingerprint,
    }
    if any(cohort.get(key) != value for key, value in expected.items()):
        raise ValueError("Development cohort fingerprint differs from the accepted data or split")

    def retain(rows: list[dict], key: str) -> list[dict]:
        ids = cohort.get(key)
        if not isinstance(ids, list) or not ids or not all(isinstance(value, str) and value for value in ids):
            raise ValueError(f"Invalid development cohort identifiers in {key}")
        requested = set(ids)
        selected = [row for row in rows if row["original_id"] in requested]
        if len(requested) != len(ids) or {row["original_id"] for row in selected} != requested:
            raise ValueError(f"Development cohort has duplicate or out-of-role identifiers in {key}")
        return selected

    train = retain(train, "train_original_ids")
    validation = retain([row for row in validation if row["true_point"]], "validation_original_ids")
    if len(validation) != len(cohort["validation_original_ids"]):
        raise ValueError("A development cohort observation has multiple measured validation inputs")
    return train, validation, {"development_cohort_sha256": sha(payload)}


def verify_acceptance_statistics(train_rows: list[dict], validation_rows: list[dict]) -> dict:
    """Compare the realized split statistics against the accepted B0 acceptance counts."""
    true_validation = [row for row in validation_rows if row["true_point"]]
    realized = {
        "train_originals": len({row["original_id"] for row in train_rows}),
        "train_expanded_inputs": len(train_rows),
        "validation_originals": len({row["original_id"] for row in validation_rows}),
        "validation_true_points": len(true_validation),
        "validation_expanded_inputs": len(validation_rows),
        "validation_groups": len({row["group"] for row in validation_rows}),
    }
    mismatches = {
        key: {"expected": expected, "realized": realized[key]}
        for key, expected in EXPECTED_SPLIT_COUNTS.items()
        if realized[key] != expected
    }
    if mismatches:
        raise ValueError(f"Acceptance split statistics mismatch: {json.dumps(mismatches)}")
    return realized


def readout_level_statistics(readouts: np.ndarray, level: str) -> dict:
    """Distribution and degeneracy diagnostics for one set of relation readouts.

    A readout dimension counts as (numerically) constant when its standard deviation is
    below READOUT_CONSTANT_STD_THRESHOLD; raw std values are always recorded so the
    threshold never silently hides near-constant behaviour. A zero g_plus means every
    relation value behind it is <= 0 (all-negative degeneracy), a zero g_minus means
    all >= 0; the correlation flags redundancy between the two dimensions.
    """
    if readouts.ndim != 2 or readouts.shape[1] != 2:
        raise ValueError("Relation readouts must have shape [rows, 2]")
    g_plus, g_minus = readouts[:, 0], readouts[:, 1]
    plus_std = float(np.std(g_plus))
    minus_std = float(np.std(g_minus))
    threshold = READOUT_CONSTANT_STD_THRESHOLD
    if plus_std < threshold or minus_std < threshold:
        correlation = float("nan")  # undefined when either dimension is constant
    else:
        correlation = float(np.corrcoef(g_plus, g_minus)[0, 1])
    return {
        "level": level,
        "rows": int(readouts.shape[0]),
        "g_plus_mean": float(np.mean(g_plus)),
        "g_plus_std": plus_std,
        "g_plus_min": float(np.min(g_plus)),
        "g_plus_max": float(np.max(g_plus)),
        "g_minus_mean": float(np.mean(g_minus)),
        "g_minus_std": minus_std,
        "g_minus_min": float(np.min(g_minus)),
        "g_minus_max": float(np.max(g_minus)),
        "g_plus_constant": bool(plus_std < threshold),
        "g_minus_constant": bool(minus_std < threshold),
        "constant_readout": bool(plus_std < threshold and minus_std < threshold),
        "constant_std_threshold": threshold,
        "g_plus_zero_fraction": float(np.mean(np.abs(g_plus) < 1e-8)),
        "g_minus_zero_fraction": float(np.mean(np.abs(g_minus) < 1e-8)),
        "g_plus_g_minus_pearson": correlation,
    }
