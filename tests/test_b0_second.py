import unittest

import torch

from b0_second_train import B0Direct, prepare_conditions


class SecondB0Tests(unittest.TestCase):
    def test_llpsense_parameter_count_and_direct_width(self):
        model = B0Direct(1045 + 13)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 135681)
        self.assertEqual(model.head[0].in_features, 1058)

    def test_rnapsec_parameter_count(self):
        model = B0Direct(1045 + 4 + 5)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 135169)
        self.assertEqual(model.head[0].in_features, 1054)

    def test_forward_concatenates_without_projection_or_mask(self):
        model = B0Direct(5).eval()
        conditions = torch.zeros(2, 1)
        protein = torch.zeros(2, 3)
        rna = torch.zeros(2, 1)
        self.assertEqual(model(conditions, protein, rna).shape, (2,))
        self.assertFalse(hasattr(model, "projections"))

    def test_missing_value_is_detected_before_mask_removal(self):
        rows = [{"conditions": [0, 7, 25, 0, 150, 0, 0, 0, 0, 0, 0, 0, 0]}]
        _, _, scaling = prepare_conditions("LLPSense", rows, rows)
        self.assertFalse(scaling["missing_mask_input"])
        self.assertTrue(scaling["all_conditions_finite"])
        bad = [{"conditions": [float("nan"), 7, 25, 0, 150, 0, 0, 0, 0, 0, 0, 0, 0]}]
        with self.assertRaises(ValueError):
            prepare_conditions("LLPSense", rows, bad)


if __name__ == "__main__":
    unittest.main()
