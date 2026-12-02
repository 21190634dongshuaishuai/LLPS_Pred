import unittest

import numpy as np

from b0_full_data import encode_protein, has_multiple_protein_records, physical_llpsense, workbook_protein
from b0_full_train import scores, transformed_conditions
from b0_train import original_observation_weights


class FullB0Tests(unittest.TestCase):
    def test_npz_conditions_return_to_physical_units(self):
        row = {
            "conc": 0.5, "pH": 0.5, "temp": 25 / 60,
            "salt": np.array([0.1, 0.075, 0.0]),
            "cagent": np.zeros(6), "glyc": 0.1,
        }
        values = physical_llpsense(row)
        self.assertEqual(len(values), 13)
        self.assertAlmostEqual(values[0], 500)
        self.assertAlmostEqual(values[3], 5)
        self.assertAlmostEqual(values[4], 150)
        self.assertAlmostEqual(values[-1], 1)

    def test_condition_transform_does_not_repeat_author_log(self):
        rows = [{"conditions": [-0.6989700043360187, 0.5, 7.4, 20.0, 0.1]}]
        values = transformed_conditions("RNAPSEC", rows)
        self.assertAlmostEqual(values[0, 0], -0.6989700043360187)
        self.assertAlmostEqual(values[0, 4], np.log1p(100))

    def test_original_observation_weight_matches_per_parent_loss(self):
        rows = [
            {"original_id": "a", "original_observation_weight": 0.5},
            {"original_id": "a", "original_observation_weight": 0.5},
            {"original_id": "b", "original_observation_weight": 1.0},
        ]
        ids = {original_id: i for i, original_id in enumerate(dict.fromkeys(row["original_id"] for row in rows))}
        parent = np.array([ids[row["original_id"]] for row in rows])
        weights = original_observation_weights(parent)
        expected = np.array([row["original_observation_weight"] * len(rows) / len(ids) for row in rows])
        np.testing.assert_allclose(weights, expected)
        losses = np.array([2.0, 4.0, 9.0])
        self.assertAlmostEqual(float(np.mean(weights * losses)), 6.0)

    def test_single_class_auc_metrics_are_not_reported(self):
        result = scores(np.array([1, 1]), np.array([0.8, 0.7]), 0.5, 0.5)
        self.assertIsNone(result["ap"])
        self.assertIsNone(result["auroc"])
        self.assertIsNone(result["mcc"])
        self.assertAlmostEqual(result["brier"], 0.065)

    def test_protein_encoding_preserves_length_and_marks_unknown(self):
        self.assertEqual(encode_protein("ACD U\nBJ"), "ACDXXX")

    def test_workbook_sequence_uses_author_decode_without_padding(self):
        sequence, _ = workbook_protein(">construct|length=3aa|residues=2-4\nACD")
        self.assertEqual(sequence, "ACD")

    def test_bare_construct_description_is_not_encoded_as_sequence(self):
        sequence, _ = workbook_protein("A fusion protein construct|length=3aa|residues=2-4\nACD")
        self.assertEqual(sequence, "ACD")

    def test_concatenated_fasta_is_quarantined(self):
        self.assertTrue(has_multiple_protein_records("sp|A|A header\nACD;>sp|B|B header\nEFG"))
        self.assertFalse(has_multiple_protein_records(">construct|residues=1-3;4-6\nACD"))

    def test_llpsense_transform_preserves_zero_and_missing_semantics(self):
        rows = [{"conditions": [0, 7, 25, 0, 150, 0, 0, 0, 0, 0, 0, 0, 0]}]
        values = transformed_conditions("LLPSense", rows)
        self.assertEqual(values[0, 0], 0)
        self.assertAlmostEqual(values[0, 4], np.log1p(150))


if __name__ == "__main__":
    unittest.main()
