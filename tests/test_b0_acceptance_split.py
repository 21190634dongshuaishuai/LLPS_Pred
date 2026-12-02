import unittest

import numpy as np

from b0_acceptance_split import apply_development_split
from b0_data import balanced_folds


class AcceptanceSplitTests(unittest.TestCase):
    def setUp(self):
        self.audit = {"original_records_sha256": "a", "model_inputs_sha256": "b"}
        self.rows = [
            {"original_id": "a", "group": "g1", "label": 0, "true_point": True},
            {"original_id": "b", "group": "g2", "label": 1, "true_point": True},
            {"original_id": "c", "group": "g3", "label": 1, "true_point": False},
            {"original_id": "c", "group": "g3", "label": 1, "true_point": False},
            {"original_id": "d", "group": "g1", "label": 1, "true_point": False},
            {"original_id": "e", "group": "g4", "label": 0, "true_point": True},
        ]

    def mapping(self):
        return {
            "schema": "llpsense_acceptance_split_v1", "seed": 2026,
            "outer_fold": 0, "source": "LLPSense",
            "original_records_sha256": "a", "model_inputs_sha256": "b",
            "role_by_original_id": {"a": "train", "b": "validation", "c": "train", "d": "train", "e": "validation"},
            "file_sha256": "mapping",
        }

    def test_role_inheritance_and_class_coverage(self):
        train, validation, metadata = apply_development_split(self.rows, self.mapping(), self.audit, 0, "LLPSense")
        self.assertEqual(len(train), 4)
        self.assertEqual(len(validation), 2)
        self.assertEqual(metadata["development_split_seed"], 2026)

    def test_group_overlap_is_rejected(self):
        mapping = self.mapping()
        mapping["role_by_original_id"]["c"] = "validation"
        mapping["role_by_original_id"]["a"] = "validation"
        with self.assertRaises(ValueError):
            apply_development_split(self.rows, mapping, self.audit, 0, "LLPSense")

    def test_missing_original_is_rejected(self):
        mapping = self.mapping()
        del mapping["role_by_original_id"]["c"]
        with self.assertRaises(ValueError):
            apply_development_split(self.rows, mapping, self.audit, 0, "LLPSense")

    def test_single_source_split_does_not_require_the_other_task(self):
        rows = [
            {"source": "LLPSense", "true_point": True, "label": index % 2, "group": "g" + str(index)}
            for index in range(40)
        ]
        result = balanced_folds(rows, np.arange(len(rows)), 2026, validation_only=True, candidate_seeds=1)
        self.assertEqual(set(result), {0, 1})

    def test_single_class_source_is_rejected(self):
        rows = [
            {"source": "LLPSense", "true_point": True, "label": 1, "group": "g" + str(index)}
            for index in range(40)
        ]
        with self.assertRaises(ValueError):
            balanced_folds(rows, np.arange(len(rows)), 2026, validation_only=True, candidate_seeds=1)


if __name__ == "__main__":
    unittest.main()
