"""B1 first-round relation branch: pairwise residue relations on top of the accepted B0.

Design contract (Notion, Study-1 architecture design, 2026-12-02 B1 candidate):

* Frozen ProtT5 residue features H[L,1024] are concatenated with a 21-column residue
  one-hot X[L,21] along the feature axis, giving F[L,1045].
* A shared per-position Linear(1045,32) + LayerNorm(32) projects F into U[L,32].
* A single-channel, condition-independent symmetric bilinear operator with a learnable
  diagonal weight D=diag(w) builds R = U D U^T / sqrt(32); the diagonal is kept, no row
  Softmax is applied.
* A parameter-free fixed nonlinear readout returns g_R = [mean(ReLU(R)), mean(ReLU(-R))]
  averaged over valid residue pairs only (padding pairs are excluded).
* The B0 global path (pooled ProtT5 + AAC + conditions) is preserved unchanged and the
  2-dim readout is concatenated at the prediction head: 1058 -> 1060 for LLPSense.
* B1-Global shares the same projection, weights and head but averages U first and
  computes a single global bilinear scalar, keeping the trainable parameter count
  identical to B1 (the key capacity-matched control).

Trainable parameters added by the branch: 1045*32+32 (proj) + 64 (LayerNorm affine)
+ 32 (w) = 33,568; the head grows by 2*128 = 256; total +33,824 over B0.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import relu

from b0_data import AMINO_ACIDS

PROTT5_DIM = 1024
ONEHOT_WIDTH = len(AMINO_ACIDS)
FEATURE_WIDTH = PROTT5_DIM + ONEHOT_WIDTH  # 1045
DEFAULT_RELATION_DIM = 32
READOUT_WIDTH = 2  # [g_plus, g_minus]
LOCAL_HEAD_WIDTH = 16
LOCAL_INITIAL_SCALES = (4.0, 16.0)


def residue_onehot(sequence: str) -> np.ndarray:
    """Per-position 21-column one-hot using the same 21-character alphabet as B0 AAC.

    The audited construct sequences only contain characters from AMINO_ACIDS (upstream
    encode_protein maps everything else to X), so an off-alphabet residue is an error
    rather than something to silently remap here.
    """
    table = {aa: index for index, aa in enumerate(AMINO_ACIDS)}
    onehot = np.zeros((len(sequence), ONEHOT_WIDTH), dtype=np.float32)
    for position, aa in enumerate(sequence):
        if aa not in table:
            raise ValueError(f"Residue {aa!r} is outside the 21-character alphabet")
        onehot[position, table[aa]] = 1.0
    return onehot


def pairwise_relation_matrix(U: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Full L x L relation matrix for diagnostics and correctness tests.

    r_ij = u_i^T diag(w) u_j / sqrt(d). Training uses the blockwise readout below to
    bound peak memory for long constructs; the equality of both paths is covered by
    tests, this reference stays in one place.
    """
    if U.shape[1] != w.shape[0]:
        raise ValueError("Relation weight width does not match projected features")
    return (U * w) @ U.T / math.sqrt(U.shape[1])


def pairwise_readout_from_matrix(R: torch.Tensor, valid_pair_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Reference readout g=[mean(ReLU(R)), mean(ReLU(-R))] on an explicit matrix.

    Used by hand-checkable numeric tests; the training path never materializes the full
    matrix for long constructs.
    """
    if valid_pair_mask is None:
        count = R.numel()
        if count == 0:
            raise ValueError("Empty relation matrix")
        g_plus = relu(R).sum() / count
        g_minus = relu(-R).sum() / count
    else:
        count = valid_pair_mask.sum()
        if int(count) == 0:
            raise ValueError("No valid residue pairs")
        g_plus = (relu(R) * valid_pair_mask).sum() / count
        g_minus = (relu(-R) * valid_pair_mask).sum() / count
    return torch.stack([g_plus, g_minus])


def global_relation_scalar(U: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """B1-Global relation value r_global = mean(U)^T diag(w) mean(U) / sqrt(d).

    Returned before the ReLU split so tests can verify the degenerate-bilinear mean
    identity mean(R) == r_global and diagnostics can report the raw value.
    """
    ubar = U.mean(dim=0)
    return (ubar * w) @ ubar / math.sqrt(U.shape[1])


class LocalContext(nn.Module):
    """Bidirectional residue attention with a head-specific sequence-distance prior."""

    def __init__(self, feature_width: int, learnable_scales: bool, head_width: int = LOCAL_HEAD_WIDTH) -> None:
        super().__init__()
        self.heads = len(LOCAL_INITIAL_SCALES)
        self.head_width = head_width
        self.output_width = self.heads * head_width
        self.qkv = nn.Linear(feature_width, 3 * self.output_width)
        log_scales = torch.tensor(LOCAL_INITIAL_SCALES, dtype=torch.float32).log()
        if learnable_scales:
            self.log_scales = nn.Parameter(log_scales)
        else:
            self.register_buffer("log_scales", log_scales)

    def scales(self) -> torch.Tensor:
        return self.log_scales.exp()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Mix the real positions of a single construct, with no causal mask."""
        length = features.shape[0]
        query, key, value = self.qkv(features).reshape(length, 3, self.heads, self.head_width).permute(1, 2, 0, 3)
        positions = torch.arange(length, dtype=features.dtype, device=features.device)
        distances = (positions[:, None] - positions[None, :]).abs()
        content = (query @ key.transpose(-1, -2)) / math.sqrt(self.head_width)
        bias = distances * (-self.log_scales).exp()[:, None, None]
        context = (content - bias).softmax(dim=-1) @ value
        return context.transpose(0, 1).reshape(length, self.output_width)


class RelationBranch(nn.Module):
    """Condition-independent single-channel relation branch shared by B1 and B1-Global.

    readout_mode="pairwise" computes per-residue-pair relations before the fixed
    nonlinear readout; "global" averages projected positions first and applies the same
    ReLU split to a single scalar. Both modes expose identical parameters so the
    comparison isolates the order of relation computation and aggregation.
    """

    def __init__(self, feature_width: int = FEATURE_WIDTH, relation_dim: int = DEFAULT_RELATION_DIM,
                 readout_mode: str = "pairwise", local_mode: str = "none") -> None:
        super().__init__()
        if readout_mode not in ("pairwise", "global"):
            raise ValueError("readout_mode must be 'pairwise' or 'global'")
        if relation_dim < 1:
            raise ValueError("relation_dim must be positive")
        if local_mode not in ("none", "fixed", "learned"):
            raise ValueError("local_mode must be 'none', 'fixed' or 'learned'")
        self.readout_mode = readout_mode
        self.relation_dim = relation_dim
        self.feature_width = feature_width
        self.local_context = None if local_mode == "none" else LocalContext(feature_width, local_mode == "learned")
        context_width = self.local_context.output_width if self.local_context is not None else 0
        self.proj = nn.Linear(feature_width + context_width, relation_dim)
        self.norm = nn.LayerNorm(relation_dim)
        self.w = nn.Parameter(torch.empty(relation_dim))
        # Zero weights would force R=0; with ReLU'(0)=0 both readout paths then receive
        # no gradient and the branch could never leave the origin. A small normal draw
        # keeps both signs representable from the first update.
        nn.init.normal_(self.w, mean=0.0, std=0.1)

    def project(self, F: torch.Tensor) -> torch.Tensor:
        """Project the original residues and, for an L arm, their local context."""
        if self.local_context is not None:
            F = torch.cat((F, self.local_context(F)), dim=-1)
        return self.norm(self.proj(F))

    def forward(self, F: torch.Tensor, valid_len: torch.Tensor, chunk_rows: int | None = None) -> torch.Tensor:
        """Relation readout for a padded batch of constructs.

        F [n, Lmax, feature_width] float32; valid_len [n] number of real residues per
        construct. Rows beyond valid_len are excluded by slicing, so padding rows never
        influence the output (padding invariance by construction, not by masking after
        the fact). Returns g [n, 2].
        """
        if F.shape[0] != valid_len.shape[0]:
            raise ValueError("Batch size mismatch between features and valid lengths")
        if F.shape[2] != self.feature_width:
            raise ValueError("Feature width does not match the projection input")
        U = self.project(F) if self.local_context is None else None
        readouts = []
        for index, length in enumerate(valid_len.tolist()):
            if length < 1:
                raise ValueError(f"Construct {index} has no valid residues")
            if length > F.shape[1]:
                raise ValueError(f"Construct {index} valid length exceeds padded width")
            U_valid = self.project(F[index, :length]) if U is None else U[index, :length]
            if self.readout_mode == "global":
                readouts.append(self._global_single(U_valid))
            else:
                readouts.append(self._pairwise_single(U_valid, chunk_rows))
        return torch.stack(readouts)

    def _pairwise_single(self, U: torch.Tensor, chunk_rows: int | None) -> torch.Tensor:
        """Per-pair relations, then fixed nonlinear readout, for one construct.

        Row blocks keep peak memory at chunk_rows x L for long sequences; sums and
        denominators (valid pairs = L*L for the homotypic case) match the full-matrix
        reference exactly in exact arithmetic.
        """
        length = U.shape[0]
        U_weighted = U * self.w
        if chunk_rows is None or chunk_rows >= length:
            R = (U_weighted @ U.T) / math.sqrt(self.relation_dim)
            g_plus = relu(R).sum() / (length * length)
            g_minus = relu(-R).sum() / (length * length)
        else:
            if chunk_rows < 1:
                raise ValueError("chunk_rows must be positive or None")
            plus_total = torch.zeros((), dtype=U.dtype, device=U.device)
            minus_total = torch.zeros((), dtype=U.dtype, device=U.device)
            for start in range(0, length, chunk_rows):
                block = (U_weighted[start:start + chunk_rows] @ U.T) / math.sqrt(self.relation_dim)
                plus_total = plus_total + relu(block).sum()
                minus_total = minus_total + relu(-block).sum()
            g_plus = plus_total / (length * length)
            g_minus = minus_total / (length * length)
        return torch.stack([g_plus, g_minus])

    def _global_single(self, U: torch.Tensor) -> torch.Tensor:
        """Aggregate first, then one global bilinear scalar with the same ReLU split."""
        r = global_relation_scalar(U, self.w)
        return torch.stack([relu(r), relu(-r)])


class B1Model(nn.Module):
    """Accepted B0 direct-fusion path plus the relation branch feeding a 1060-wide head.

    The B0 features (pooled ProtT5 + AAC [+ RNA composition] + conditions) enter the
    head unchanged; only the 2-dim relation readout is appended, so the sole shape
    change against B0Direct is the head input width. Conditions are NOT visible to the
    relation branch: with fixed parameters the readout depends on the sequence only.
    """

    def __init__(self, input_width: int, feature_width: int = FEATURE_WIDTH,
                 relation_dim: int = DEFAULT_RELATION_DIM, readout_mode: str = "pairwise",
                 dropout: float = 0.1, local_mode: str = "none") -> None:
        super().__init__()
        self.relation = RelationBranch(feature_width, relation_dim, readout_mode, local_mode)
        self.readout_mode = readout_mode
        self.head = nn.Sequential(
            nn.Linear(input_width + READOUT_WIDTH, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def relation_readout(self, F: torch.Tensor, valid_len: torch.Tensor,
                         chunk_rows: int | None = None) -> torch.Tensor:
        return self.relation(F, valid_len, chunk_rows)

    def fusion_logits(self, b0_features: torch.Tensor, g_readout: torch.Tensor) -> torch.Tensor:
        """Final prediction from the preserved B0 features and the relation readout.

        b0_features [n, input_width] already concatenates pooled sequence features and
        conditions in the B0 order; g_readout [n, 2] comes from relation_readout.
        """
        if b0_features.shape[1] != self.head[0].in_features - READOUT_WIDTH:
            raise ValueError("B0 feature width does not match the head input")
        return self.head(torch.cat([b0_features, g_readout], dim=-1)).squeeze(-1)


class ResidueStore:
    """Per-construct residue features and sequences for on-the-fly relation batches.

    Frozen input tensors can be preloaded on the training device, or built on demand
    from the on-disk dtype. The trainable projection and relation readout are evaluated
    from these inputs at every update.
    """

    def __init__(self, residues: dict[str, np.ndarray], sequences: dict[str, str]) -> None:
        self.residues = residues
        self.sequences = sequences
        self.frozen_features: dict[str, torch.Tensor] | None = None

    def __len__(self) -> int:
        return len(self.residues)

    def _construct_features(self, cid: str) -> torch.Tensor:
        if cid not in self.residues or cid not in self.sequences:
            raise ValueError(f"Construct {cid} is missing from the residue store")
        hidden = self.residues[cid].astype(np.float32)
        onehot = residue_onehot(self.sequences[cid])
        if hidden.shape[0] != onehot.shape[0]:
            raise ValueError(f"Residue cache length differs from sequence length: {cid}")
        return torch.from_numpy(np.concatenate([hidden, onehot], axis=1))

    def preload(self, device: str) -> None:
        """Transfer the immutable per-residue inputs once before training."""
        self.frozen_features = {cid: self._construct_features(cid).to(device) for cid in self.residues}

    def padded_batch(self, construct_ids: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Build [n, Lmax, 1045] float32 features and CPU valid lengths for a batch."""
        if not construct_ids:
            raise ValueError("Empty relation batch")
        if self.frozen_features is None:
            per_construct = [self._construct_features(cid) for cid in construct_ids]
        else:
            per_construct = [self.frozen_features[cid] for cid in construct_ids]
        valid = [item.shape[0] for item in per_construct]
        width = per_construct[0].shape[1]
        padded = per_construct[0].new_zeros((len(per_construct), max(valid), width))
        for index, item in enumerate(per_construct):
            padded[index, :item.shape[0]] = item
        return padded, torch.tensor(valid, dtype=torch.int64)


def load_residue_store(features_dir: Path, construct_ids: set[str], sequences: dict[str, str]) -> ResidueStore:
    """Load and verify residue-level ProtT5 caches for the requested constructs.

    The caller must already have verified that sequences match the audited data via
    embedding_summary.model_input_sha256; this check binds each cache file to the
    audited sequence length and finite values, per the B1 engineering constraints.
    """
    if not sequences:
        raise ValueError("No construct sequences provided for residue loading")
    residues: dict[str, np.ndarray] = {}
    for cid in sorted(construct_ids):
        if cid not in sequences:
            raise ValueError(f"No audited sequence for construct {cid}")
        path = features_dir / "residue" / f"{cid}.npy"
        if not path.is_file():
            raise ValueError(f"Missing residue cache file: {path}")
        values = np.load(path, allow_pickle=False)
        expected = (len(sequences[cid]), PROTT5_DIM)
        if values.shape != expected:
            raise ValueError(f"Residue cache shape {values.shape} != {expected}: {cid}")
        if not np.isfinite(values.astype(np.float64)).all():
            raise ValueError(f"Nonfinite values in residue cache: {cid}")
        residues[cid] = values
    return ResidueStore(residues, {cid: sequences[cid] for cid in residues})
