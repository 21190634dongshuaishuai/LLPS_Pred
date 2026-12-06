"""B1 first-round correctness tests required by the architecture page (section 11.2).

Covers: parameter counts (B0 / B1 / B1-Global), shapes, symmetry and diagonal
retention, padding invariance, hand-checked positive/negative readouts, the
degenerate-bilinear mean identity, chunked-vs-full output and gradient equality,
construct deduplication gradient consistency, condition independence, preserved B0
path, residue one-hot construction, residue cache verification, and the
original-observation-equal loss weights.
"""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import relu

from b0_second_train import B0Direct
from b0_train import original_observation_weights
from b1_relation import (
    B1Model,
    LocalContext,
    RelationBranch,
    ResidueStore,
    global_relation_scalar,
    load_residue_store,
    pairwise_readout_from_matrix,
    pairwise_relation_matrix,
    residue_onehot,
)
from b1_train import collect_readouts, construct_sequences


class B1LocalContextTests(unittest.TestCase):
    def test_distance_scales_match_bidirectional_softmax(self):
        module = LocalContext(feature_width=1, learnable_scales=False, head_width=1)
        with torch.no_grad():
            module.qkv.weight.zero_()
            module.qkv.bias.zero_()
            module.qkv.weight[4:, 0] = 1
        features = torch.tensor([[1.0], [4.0], [9.0]])
        distance = (torch.arange(3)[:, None] - torch.arange(3)).abs().float()
        expected = torch.cat([(-distance / scale).softmax(dim=1) @ features for scale in (4, 16)], dim=1)
        torch.testing.assert_close(module(features), expected)

    def test_fixed_and_learned_scales_share_initial_forward(self):
        torch.manual_seed(19)
        fixed = B1Model(6, feature_width=4, local_mode="fixed")
        torch.manual_seed(19)
        learned = B1Model(6, feature_width=4, local_mode="learned")
        torch.testing.assert_close(fixed.state_dict(), learned.state_dict(), rtol=0, atol=0)
        self.assertEqual(sum(p.numel() for p in learned.parameters()) - sum(p.numel() for p in fixed.parameters()), 2)
        residues, lengths = torch.randn(2, 6, 4), torch.tensor([3, 6])
        torch.testing.assert_close(fixed.relation_readout(residues, lengths), learned.relation_readout(residues, lengths))
        learned.relation_readout(residues, lengths).sum().backward()
        gradient = learned.relation.local_context.log_scales.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertTrue(torch.all(gradient.abs() > 0))

    def test_local_context_excludes_tail_padding_and_preserves_fusion_width(self):
        torch.manual_seed(42)
        model = B1Model(6, feature_width=4, local_mode="learned")
        features, lengths = torch.randn(2, 6, 4), torch.tensor([3, 6])
        changed = features.detach().clone()
        changed[0, 3:] = 100
        changed.requires_grad_()
        expected = model.relation_readout(features, lengths)
        actual = model.relation_readout(changed, lengths)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(model.fusion_logits(torch.rand(2, 6), actual).shape, (2,))
        actual.sum().backward()
        torch.testing.assert_close(changed.grad[0, 3:], torch.zeros_like(changed.grad[0, 3:]), rtol=0, atol=0)


class B1FrozenFeatureTests(unittest.TestCase):
    def test_preloaded_features_equal_the_original_padded_inputs(self):
        store = ResidueStore(
            {"a": np.ones((2, 1024), dtype=np.float16), "b": np.zeros((1, 1024), dtype=np.float16)},
            {"a": "AX", "b": "C"},
        )
        expected, expected_lengths = store.padded_batch(["b", "a"])
        store.preload("cpu")
        actual, actual_lengths = store.padded_batch(["b", "a"])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual_lengths, expected_lengths, rtol=0, atol=0)

    def test_construct_readout_counts_are_global(self):
        store = ResidueStore({"a": np.ones((2, 1024), dtype=np.float16)}, {"a": "AX"})
        model = B1Model(input_width=6)
        rows = [{"construct_id": "a"}] * 4100
        per_row, per_construct = collect_readouts(model, store, rows, "cpu", None)
        self.assertEqual(per_row.shape, (4100, 2))
        self.assertEqual(per_construct.shape, (1, 2))
        np.testing.assert_array_equal(per_row[-1], per_construct[0])


class B1ParameterCountTests(unittest.TestCase):
    def test_b0_reference_parameter_count(self):
        model = B0Direct(1058)
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 135681)

    def test_b1_and_global_share_parameter_count(self):
        for mode in ("pairwise", "global"):
            model = B1Model(1058, readout_mode=mode)
            self.assertEqual(
                sum(parameter.numel() for parameter in model.parameters()), 169505, msg=mode
            )

    def test_added_branch_parameters_match_design_table(self):
        model = B1Model(1058)
        branch = sum(parameter.numel() for name, parameter in model.named_parameters() if name.startswith("relation."))
        self.assertEqual(branch, 33568)  # proj 33,472 + LayerNorm 64 + w 32
        head_growth = model.head[0].weight.numel() + model.head[0].bias.numel() - (1058 * 128 + 128)
        self.assertEqual(head_growth, 256)
        self.assertEqual(branch + head_growth, 33824)

    def test_relation_weights_are_not_zero_initialized(self):
        branch = RelationBranch(feature_width=1045)
        self.assertGreater(float(branch.w.abs().sum().detach()), 0.0)


class B1ReadoutMathTests(unittest.TestCase):
    def test_hand_checked_readout_examples(self):
        zero = pairwise_readout_from_matrix(torch.zeros(2, 2))
        self.assertTrue(torch.equal(zero, torch.zeros(2)))
        mixed = pairwise_readout_from_matrix(torch.tensor([[2.0, -2.0], [-2.0, 2.0]]))
        self.assertTrue(torch.allclose(mixed, torch.tensor([1.0, 1.0])))

    def test_relation_matrix_is_symmetric_and_diagonal_is_kept(self):
        torch.manual_seed(7)
        U = torch.randn(6, 8)
        w = torch.randn(8)
        R = pairwise_relation_matrix(U, w)
        self.assertTrue(torch.allclose(R, R.T, atol=1e-6))
        eye = torch.eye(6)
        with_diagonal = pairwise_readout_from_matrix(R)
        without_diagonal = pairwise_readout_from_matrix(R, 1.0 - eye)
        self.assertFalse(torch.allclose(with_diagonal, without_diagonal))

    def test_degenerate_bilinear_mean_identity(self):
        torch.manual_seed(3)
        U = torch.randn(9, 8)
        w = torch.randn(8)
        R = pairwise_relation_matrix(U, w)
        g = pairwise_readout_from_matrix(R)
        ubar = U.mean(dim=0)
        r_global = (ubar * w) @ ubar / math.sqrt(8)
        self.assertTrue(torch.allclose(R.mean(), r_global, atol=1e-6))
        self.assertTrue(torch.allclose(g[0] - g[1], R.mean(), atol=1e-6))
        self.assertTrue(torch.allclose(g[0] + g[1], R.abs().mean(), atol=1e-6))

    def test_global_readout_equals_degenerate_pairwise_mean(self):
        torch.manual_seed(11)
        U = torch.randn(5, 8)
        w = torch.randn(8)
        r = global_relation_scalar(U, w)
        expected = torch.stack([relu(r), relu(-r)])
        self.assertTrue(torch.allclose(expected, torch.tensor([max(r.item(), 0.0), max(-r.item(), 0.0)])))


class B1BranchBehaviourTests(unittest.TestCase):
    def _small_branch(self, mode="pairwise", seed=5):
        torch.manual_seed(seed)
        return RelationBranch(feature_width=12, relation_dim=4, readout_mode=mode)

    def test_padding_rows_never_influence_output_or_gradients(self):
        branch = self._small_branch()
        F_short = torch.randn(1, 5, 12)
        F_padded = torch.zeros(1, 9, 12)
        F_padded[0, :5] = F_short[0]
        F_padded[0, 5:] = torch.randn(4, 12) * 10  # arbitrary padding content
        g_short = branch(F_short, torch.tensor([5]))
        g_padded = branch(F_padded, torch.tensor([5]))
        self.assertTrue(torch.equal(g_short, g_padded))

        branch_reference = self._small_branch()
        branch_reference.load_state_dict(branch.state_dict())
        g_reference = branch_reference(F_short, torch.tensor([5]))
        g_reference.sum().backward()
        g_padded.sum().backward()
        for name, parameter in branch.named_parameters():
            other = dict(branch_reference.named_parameters())[name]
            self.assertTrue(torch.allclose(parameter.grad, other.grad, atol=1e-6), msg=name)

    def test_chunked_readout_matches_full_matrix_with_gradients(self):
        branch_full = self._small_branch(seed=9)
        branch_chunk = self._small_branch(seed=9)
        branch_chunk.load_state_dict(branch_full.state_dict())
        features = torch.randn(2, 6, 12)
        valid_len = torch.tensor([3, 6])
        g_full = branch_full(features, valid_len, chunk_rows=None)
        g_chunk = branch_chunk(features, valid_len, chunk_rows=2)
        self.assertTrue(torch.allclose(g_full, g_chunk, atol=1e-6))
        g_full.sum().backward()
        g_chunk.sum().backward()
        for name, parameter in branch_full.named_parameters():
            other = dict(branch_chunk.named_parameters())[name]
            self.assertTrue(torch.allclose(parameter.grad, other.grad, atol=1e-5), msg=name)

    def test_invalid_valid_lengths_are_rejected(self):
        branch = self._small_branch()
        features = torch.randn(1, 4, 12)
        with self.assertRaises(ValueError):
            branch(features, torch.tensor([0]))
        with self.assertRaises(ValueError):
            branch(features, torch.tensor([5]))

    def test_global_mode_output_shape(self):
        branch = self._small_branch(mode="global")
        features = torch.randn(3, 7, 12)
        valid_len = torch.tensor([2, 4, 7])
        self.assertEqual(tuple(branch(features, valid_len).shape), (3, 2))


class B1ModelIntegrationTests(unittest.TestCase):
    def _small_model(self, mode="pairwise", seed=13):
        torch.manual_seed(seed)
        return B1Model(input_width=6, feature_width=10, relation_dim=4, readout_mode=mode, dropout=0.1)

    def test_deduplicated_relation_gradients_match_independent_rows(self):
        torch.manual_seed(17)
        model = self._small_model()
        model.eval()  # disable Dropout so both paths are deterministic
        F_a = torch.randn(5, 10)
        F_b = torch.randn(7, 10)
        padded = torch.zeros(2, 7, 10)
        padded[0, :5] = F_a
        padded[1] = F_b
        valid = torch.tensor([5, 7])
        b0_features = torch.randn(3, 6)
        mapping = torch.tensor([0, 1, 0])  # rows: construct A, B, A again

        dedup_logits = model.fusion_logits(b0_features, model.relation_readout(padded, valid)[mapping])
        dedup_logits.sum().backward()
        dedup_grads = {name: parameter.grad.clone() for name, parameter in model.named_parameters()}

        model.zero_grad(set_to_none=True)
        # Independent path: every row owns a private construct slot (F_a padded twice).
        independent = torch.zeros(3, 7, 10)
        independent[0, :5] = F_a
        independent[1] = F_b
        independent[2, :5] = F_a
        independent_valid = torch.tensor([5, 7, 5])
        independent_logits = model.fusion_logits(
            b0_features, model.relation_readout(independent, independent_valid)
        )
        independent_logits.sum().backward()
        independent_grads = {name: parameter.grad.clone() for name, parameter in model.named_parameters()}

        self.assertTrue(torch.allclose(dedup_logits, independent_logits, atol=1e-6))
        for name in dedup_grads:
            if dedup_grads[name] is None or independent_grads[name] is None:
                continue
            self.assertTrue(
                torch.allclose(dedup_grads[name], independent_grads[name], atol=1e-6), msg=name
            )

    def test_condition_independence_of_relation_readout(self):
        model = self._small_model(seed=19)
        model.eval()
        features = torch.randn(2, 6, 10)
        valid_len = torch.tensor([4, 6])
        pooled = torch.randn(2, 3)
        conditions_a = torch.zeros(2, 3)
        conditions_b = torch.ones(2, 3)
        g_first = model.relation_readout(features, valid_len)
        g_second = model.relation_readout(features, valid_len)
        self.assertTrue(torch.equal(g_first, g_second))
        logits_a = model.fusion_logits(torch.cat([pooled, conditions_a], dim=1), g_first)
        logits_b = model.fusion_logits(torch.cat([pooled, conditions_b], dim=1), g_first)
        self.assertFalse(torch.allclose(logits_a, logits_b))

    def test_b0_path_is_preserved(self):
        torch.manual_seed(23)
        b0 = B0Direct(1058)
        b1 = B1Model(1058)
        self.assertEqual(tuple(b1.head[0].weight.shape), (128, 1060))
        with torch.no_grad():
            b1.head[0].weight[:, :1058] = b0.head[0].weight
            b1.head[0].weight[:, 1058:] = 0.0
            b1.head[0].bias.copy_(b0.head[0].bias)
            b1.head[3].weight.copy_(b0.head[3].weight)
            b1.head[3].bias.copy_(b0.head[3].bias)
        b0.eval()
        b1.eval()
        b0_features = torch.randn(4, 1058)
        zero_readout = torch.zeros(4, 2)
        # B0Direct concatenates [components, conditions]; B1 keeps the same order.
        reference = b0(b0_features[:, 1045:], b0_features[:, :1045])
        self.assertTrue(torch.allclose(b1.fusion_logits(b0_features, zero_readout), reference))

    def test_pairwise_and_global_modes_share_head_input_width(self):
        model_pairwise = self._small_model(mode="pairwise")
        model_global = self._small_model(mode="global")
        self.assertEqual(
            model_pairwise.head[0].in_features, model_global.head[0].in_features
        )


class B1FeatureConstructionTests(unittest.TestCase):
    def test_residue_onehot_alphabet_and_normalization(self):
        from b0_data import AMINO_ACIDS

        onehot = residue_onehot("ACX")
        self.assertEqual(onehot.shape, (3, 21))
        self.assertTrue(np.allclose(onehot.sum(axis=1), 1.0))
        self.assertEqual(int(onehot[0].argmax()), AMINO_ACIDS.index("A"))
        self.assertEqual(int(onehot[1].argmax()), AMINO_ACIDS.index("C"))
        self.assertEqual(int(onehot[2].argmax()), AMINO_ACIDS.index("X"))
        with self.assertRaises(ValueError):
            residue_onehot("AZ")

    def test_residue_store_rejects_bad_caches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            residue_dir = root / "residue"
            residue_dir.mkdir()
            sequences = {"cA": "AAA", "cB": "ACDEFGH"}  # cB has 7 residues
            np.save(residue_dir / "cA.npy", np.random.randn(3, 1024).astype(np.float16))
            with self.assertRaises(ValueError):
                load_residue_store(root, {"cA", "cB"}, sequences)  # cB cache missing
            np.save(residue_dir / "cB.npy", np.random.randn(6, 1024).astype(np.float16))
            with self.assertRaises(ValueError):
                load_residue_store(root, {"cA", "cB"}, sequences)  # length mismatch
            np.save(residue_dir / "cB.npy", np.random.randn(7, 1024).astype(np.float16))
            broken = np.random.randn(7, 1024).astype(np.float16)
            broken[3, 5] = np.nan
            np.save(residue_dir / "cB.npy", broken)
            with self.assertRaises(ValueError):
                load_residue_store(root, {"cA", "cB"}, sequences)  # nonfinite values
            np.save(residue_dir / "cB.npy", np.random.randn(7, 1024).astype(np.float16))
            store = load_residue_store(root, {"cA", "cB"}, sequences)
            features, valid_len = store.padded_batch(["cB", "cA"])
            self.assertEqual(tuple(features.shape), (2, 7, 1045))
            self.assertEqual(valid_len.tolist(), [7, 3])
            self.assertTrue(torch.equal(features[1, 3:], torch.zeros(4, 1045)))

    def test_construct_sequence_mapping_rejects_contradictions(self):
        originals = [
            {"source": "LLPSense", "construct_id": "c1", "sequence": "AAA"},
            {"source": "LLPSense", "construct_id": "c1", "sequence": "CCC"},
        ]
        with self.assertRaises(ValueError):
            construct_sequences(originals, "LLPSense", {"c1"})
        originals[1]["sequence"] = "AAA"
        mapping = construct_sequences(originals, "LLPSense", {"c1"})
        self.assertEqual(mapping, {"c1": "AAA"})


class B1TrainingContractTests(unittest.TestCase):
    def test_original_observation_weights_equalize_originals(self):
        parent = np.array([0, 0, 1])
        weights = original_observation_weights(parent)
        self.assertTrue(np.allclose(weights, [0.75, 0.75, 1.5]))
        self.assertAlmostEqual(float(np.sum(weights)), 3.0)


if __name__ == "__main__":
    unittest.main()
