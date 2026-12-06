"""Tests for the shared training runtime: acceptance-split enforcement, readout
constancy diagnostics, EarlyStopper improvement flag, and gradient health checks.

GPU/CPU numerical consistency tests are included here and skipped automatically on
machines without CUDA (the A100 acceptance run executes them).
"""

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from b0_third_train import EarlyStopper
from b1_relation import B1Model
from b1_train import gradient_health
from training_runtime import (
    EXPECTED_SPLIT_COUNTS,
    EXPECTED_SPLIT_SHA256,
    READOUT_CONSTANT_STD_THRESHOLD,
    configure_deterministic_runtime,
    device_info,
    load_development_cohort,
    load_verified_split,
    readout_level_statistics,
    verify_acceptance_statistics,
)


def acceptance_like_rows() -> tuple[list[dict], list[dict]]:
    """Build Train/Validation row lists that reproduce the accepted split statistics."""
    train = []
    for i in range(EXPECTED_SPLIT_COUNTS["train_originals"]):
        original_id = f"orig_train_{i:05}"
        # First original contributes two expanded rows, the rest one: keeps the
        # expanded count one above the original count.
        expanded = 2 if i == 0 else 1
        for j in range(expanded):
            train.append({
                "original_id": original_id,
                "label": i % 2,
                "true_point": j == 0,
                "group": f"group_train_{i % 133}",
            })
    needed = EXPECTED_SPLIT_COUNTS["train_expanded_inputs"] - len(train)
    train.extend(dict(train[-1]) for _ in range(needed))
    train[-1] = {**train[-1], "original_id": "orig_train_00000"}

    validation = []
    true_points_left = EXPECTED_SPLIT_COUNTS["validation_true_points"]
    for i in range(EXPECTED_SPLIT_COUNTS["validation_originals"]):
        is_true = true_points_left > 0
        true_points_left -= 1 if is_true else 0
        validation.append({
            "original_id": f"orig_valid_{i:05}",
            "label": i % 2,
            "true_point": is_true,
            "group": f"group_valid_{i % EXPECTED_SPLIT_COUNTS['validation_groups']}",
        })
    needed = EXPECTED_SPLIT_COUNTS["validation_expanded_inputs"] - len(validation)
    validation.extend({**validation[-1], "original_id": validation[-1]["original_id"]} for _ in range(needed))
    return train, validation


class AcceptanceStatisticsTests(unittest.TestCase):
    def test_accepted_statistics_pass(self):
        train, validation = acceptance_like_rows()
        realized = verify_acceptance_statistics(train, validation)
        self.assertEqual(realized, EXPECTED_SPLIT_COUNTS)

    def test_any_statistic_mismatch_stops(self):
        train, validation = acceptance_like_rows()
        validation.pop()
        with self.assertRaises(ValueError):
            verify_acceptance_statistics(train, validation)

    def test_split_fingerprint_mismatch_stops(self):
        train, validation = acceptance_like_rows()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "development_split.json"
            mapping = {
                "schema": "llpsense_acceptance_split_v1",
                "outer_fold": 0,
                "source": "LLPSense",
                "seed": 2026,
                "role_by_original_id": {},
                "original_records_sha256": "0" * 64,
                "model_inputs_sha256": "0" * 64,
            }
            path.write_text(json.dumps(mapping))
            # Fingerprint differs from the accepted constant; verification must stop
            # before even touching the mapping content.
            with self.assertRaises(ValueError) as caught:
                load_verified_split(path, [], {"original_records_sha256": "0" * 64}, 0, "LLPSense")
            self.assertIn("fingerprint mismatch", str(caught.exception))
        # The realized statistics equal the expected ones for the valid rows.
        verify_acceptance_statistics(train, validation)

    def test_expected_fingerprint_constant_is_64_hex(self):
        self.assertEqual(len(EXPECTED_SPLIT_SHA256), 64)
        int(EXPECTED_SPLIT_SHA256, 16)  # raises if not hexadecimal


class ReadoutConstancyTests(unittest.TestCase):
    def test_nonzero_constant_readout_is_detected(self):
        readouts = np.full((500, 2), 0.37, dtype=np.float64)  # constant, not zero
        stats = readout_level_statistics(readouts, "construct")
        self.assertTrue(stats["g_plus_constant"])
        self.assertTrue(stats["g_minus_constant"])
        self.assertTrue(stats["constant_readout"])
        self.assertAlmostEqual(stats["g_plus_std"], 0.0)
        self.assertAlmostEqual(stats["g_plus_mean"], 0.37)
        self.assertTrue(math.isnan(stats["g_plus_g_minus_pearson"]))

    def test_varying_readout_is_not_constant_and_correlation_recorded(self):
        rng = np.random.default_rng(3)
        plus = np.abs(rng.normal(size=400)) + 0.1
        minus = np.abs(rng.normal(size=400)) + 0.1
        stats = readout_level_statistics(np.stack([plus, minus], axis=1), "record")
        self.assertFalse(stats["g_plus_constant"])
        self.assertFalse(stats["g_minus_constant"])
        self.assertFalse(stats["constant_readout"])
        self.assertGreater(stats["g_plus_g_minus_pearson"], -1.0)
        self.assertLess(stats["g_plus_g_minus_pearson"], 1.0)
        self.assertEqual(stats["constant_std_threshold"], READOUT_CONSTANT_STD_THRESHOLD)
        for key in ("g_plus_mean", "g_plus_std", "g_plus_min", "g_plus_max",
                    "g_minus_mean", "g_minus_std", "g_minus_min", "g_minus_max",
                    "g_plus_zero_fraction", "g_minus_zero_fraction"):
            self.assertIn(key, stats)

    def test_perfectly_correlated_dimensions_report_correlation_one(self):
        plus = np.linspace(0.1, 2.0, 100)
        stats = readout_level_statistics(np.stack([plus, plus * 2], axis=1), "record")
        self.assertAlmostEqual(stats["g_plus_g_minus_pearson"], 1.0, places=6)


class EarlyStopperFlagTests(unittest.TestCase):
    def test_bce_selects_and_restores_the_earliest_minimum(self):
        model = torch.nn.Linear(1, 1)
        stopper = EarlyStopper(2, selection="bce")
        with torch.no_grad():
            for step, bce in ((0, 0.1), (100, 0.7), (200, 0.6), (300, 0.6), (400, 0.8)):
                model.weight.fill_(step)
                self.assertEqual(stopper.update(step, bce, model), step == 400)
        self.assertEqual(stopper.best_step, 200)
        self.assertEqual(stopper.best_value, 0.6)
        stopper.restore(model)
        self.assertEqual(model.weight.item(), 200)

    def test_improved_last_check_tracks_best_updates(self):
        model = torch.nn.Linear(1, 1)
        stopper = EarlyStopper(5)
        self.assertFalse(stopper.update(0, 0.9, model))  # step 0 diagnostic
        self.assertFalse(stopper.improved_last_check)
        # update() returns "should stop"; the improvement flag is separate.
        self.assertFalse(stopper.update(100, 0.5, model))
        self.assertTrue(stopper.improved_last_check)
        self.assertFalse(stopper.update(200, 0.4, model))
        self.assertFalse(stopper.improved_last_check)
        self.assertEqual(stopper.best_step, 100)


class DevelopmentCohortTests(unittest.TestCase):
    def test_uses_original_roles_and_keeps_only_validation_true_points(self):
        train = [
            {"original_id": "train_a", "id": "a1", "true_point": False},
            {"original_id": "train_b", "id": "b1", "true_point": True},
            {"original_id": "train_a", "id": "a2", "true_point": False},
        ]
        validation = [
            {"original_id": "val_a", "id": "v1", "true_point": True},
            {"original_id": "val_b", "id": "v2", "true_point": False},
        ]
        audit = {"original_records_sha256": "a" * 64, "model_inputs_sha256": "b" * 64}
        cohort = {
            "schema": "verified_development_cohort_v1", **audit,
            "development_split_sha256": "c" * 64,
            "train_original_ids": ["train_a"], "validation_original_ids": ["val_a"],
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cohort.json"
            path.write_text(json.dumps(cohort))
            actual_train, actual_val, metadata = load_development_cohort(path, train, validation, audit, "c" * 64)
            self.assertEqual([row["id"] for row in actual_train], ["a1", "a2"])
            self.assertEqual([row["id"] for row in actual_val], ["v1"])
            self.assertIn("development_cohort_sha256", metadata)
            for invalid_id in ("train_b", "val_b", "holdout"):
                cohort["validation_original_ids"] = [invalid_id]
                path.write_text(json.dumps(cohort))
                with self.assertRaises(ValueError):
                    load_development_cohort(path, train, validation, audit, "c" * 64)
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load_development_cohort(path, train, validation, audit, "d" * 64)


class GradientHealthTests(unittest.TestCase):
    def test_all_relation_parameters_receive_gradients(self):
        torch.manual_seed(0)
        model = B1Model(input_width=6, feature_width=10, relation_dim=4)
        features = torch.randn(2, 6, 10)
        valid_len = torch.tensor([4, 6])
        logits = model.fusion_logits(torch.randn(2, 6), model.relation_readout(features, valid_len))
        logits.sum().backward()
        health = gradient_health(model)
        self.assertTrue(health["all_alive"])
        for key in ("relation.proj.weight", "relation.proj.bias",
                    "relation.norm.weight", "relation.norm.bias", "relation.w"):
            self.assertTrue(health[key]["has_gradient"], msg=key)
            self.assertGreater(health[key]["grad_norm"], 0.0, msg=key)


class DeviceConsistencyTests(unittest.TestCase):
    """CPU/GPU numerical consistency; runs only where CUDA is available (A100验收)."""

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device required")
    def test_relation_branch_matches_between_cpu_and_cuda(self):
        torch.manual_seed(11)
        model = B1Model(input_width=6, feature_width=10, relation_dim=4, dropout=0.0)
        model.eval()
        features = torch.randn(3, 7, 10, dtype=torch.float64).float()
        valid_len = torch.tensor([5, 7, 3])
        b0_features = torch.randn(3, 6)
        with torch.inference_mode():
            cpu_logits = model.fusion_logits(b0_features, model.relation_readout(features, valid_len))
            # load_state_dict copies values into existing parameters, so the model must
            # be moved to CUDA first; loading the CPU state then keeps one device.
            cuda_model = B1Model(input_width=6, feature_width=10, relation_dim=4, dropout=0.0).cuda()
            cuda_model.load_state_dict(model.state_dict())
            cuda_model.eval()
            cuda_logits = cuda_model.fusion_logits(
                b0_features.cuda(), cuda_model.relation_readout(features.cuda(), valid_len.cuda())
            ).cpu()
        self.assertTrue(torch.allclose(cpu_logits, cuda_logits, atol=1e-5, rtol=1e-5))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device required")
    def test_b0_direct_matches_between_cpu_and_cuda(self):
        from b0_second_train import B0Direct

        torch.manual_seed(13)
        model = B0Direct(1058)
        model.eval()
        conditions = torch.randn(8, 13)
        components = torch.randn(8, 1045)
        with torch.inference_mode():
            cpu_logits = model(conditions, components)
            cuda_model = B0Direct(1058).cuda()
            cuda_model.load_state_dict(model.state_dict())
            cuda_model.eval()
            cuda_logits = cuda_model(conditions.cuda(), components.cuda()).cpu()
        self.assertTrue(torch.allclose(cpu_logits, cuda_logits, atol=1e-5, rtol=1e-5))


class SeedAndRuntimeTests(unittest.TestCase):
    def test_b1_and_global_share_identical_seeded_initialization(self):
        torch.manual_seed(42)
        pairwise = B1Model(1058, readout_mode="pairwise")
        torch.manual_seed(42)
        global_mode = B1Model(1058, readout_mode="global")
        self.assertEqual(
            {name: value.shape for name, value in pairwise.state_dict().items()},
            {name: value.shape for name, value in global_mode.state_dict().items()},
        )
        for (name_a, value_a), (name_b, value_b) in zip(
            pairwise.state_dict().items(), global_mode.state_dict().items(), strict=True
        ):
            self.assertEqual(name_a, name_b)
            self.assertTrue(torch.equal(value_a, value_b), msg=name_a)

    def test_configure_runtime_rejects_unknown_device(self):
        with self.assertRaises(ValueError):
            configure_deterministic_runtime("tpu")

    def test_device_info_reports_cpu_shape(self):
        info = device_info("cpu")
        self.assertEqual(info["device"], "cpu")
        self.assertIn("torch", info)


if __name__ == "__main__":
    unittest.main()
