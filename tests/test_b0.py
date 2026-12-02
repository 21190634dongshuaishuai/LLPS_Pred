import unittest

import numpy as np

from b0_data import balanced_folds, condition_quantity, expand_conditions, read_rnapsec_conditions
from b0_train import original_observation_weights, standardize_conditions


class B0Tests(unittest.TestCase):
    def test_author_bounds_and_room_temperature(self):
        self.assertEqual(condition_quantity("-10", "Conc"), ("upper_bound", None, 10.0))
        self.assertEqual(condition_quantity("10-", "Conc"), ("lower_bound", 10.0, None))
        self.assertEqual(condition_quantity("0", "NaCl"), ("scalar", 0.0, 0.0))
        self.assertIsNone(condition_quantity("RT", "temp"))
        self.assertGreater(len(expand_conditions("LLPSense", [0, 7, "RT", 0, 0, 0, 0, 0, 0, 0, 0, 0, "-10"], 42)), 1)

    def test_concentrations_already_logged_are_preserved(self):
        values = read_rnapsec_conditions(dict(
            protein_conc_log="-1", rna_conc_log="-0.5", pH="7", temp="25",
            ionic_strength="0.1",
        ))
        self.assertEqual(values[:2], [-1.0, -0.5])
        self.assertAlmostEqual(expand_conditions("RNAPSEC", values, 42)[0][-1], np.log1p(100))

    def test_weighted_point_loss_equals_average_original_loss(self):
        parent = np.array([0, 1, 1, 1, 2, 2])
        loss = np.array([2.0, 5, 7, 9, 11, 19])
        weights = original_observation_weights(parent)
        self.assertAlmostEqual(float(np.mean(weights * loss)), (2 + 7 + 15) / 3)

    def test_standardization_separates_physical_zero_and_missing(self):
        train = np.array([[0.0, np.nan, 2.0], [2.0, np.nan, 2.0]])
        validation = np.array([[10.0, np.nan, np.nan], [np.nan, 100, 2.0]])
        x, v, stats = standardize_conditions(train, validation)
        self.assertEqual(stats["mean"], [1.0, 0.0, 2.0])
        self.assertEqual(x[0].tolist(), [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        self.assertEqual(v[0].tolist(), [9.0, 0.0, 0.0, 0.0, 1.0, 1.0])

    def test_inner_split_requires_two_usable_parts(self):
        records = [
            {"source": source, "label": label, "true_point": True, "group": f"g{i}"}
            for i in range(15)
            for label in (0, 1)
            for source in ("LLPSense", "RNAPSEC")
            for _ in range(2)
            if source == "LLPSense" or i % 4 == 0
        ]
        assignment = balanced_folds(records, np.arange(len(records)), 142, validation_only=True)
        for split in (0, 1):
            self.assertEqual({r["label"] for r, a in zip(records, assignment) if a == split and r["source"] == "RNAPSEC"}, {0, 1})


if __name__ == "__main__":
    unittest.main()
