import unittest

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from b0_curve_replay import bce_from_logits


class CurveReplayTests(unittest.TestCase):
    def test_validation_bce_matches_torch_logits_loss(self):
        logits = np.array([-1.0, 0.0, 2.0], dtype=np.float32)
        labels = np.array([0, 1, 1])
        expected = binary_cross_entropy_with_logits(
            torch.from_numpy(logits), torch.from_numpy(labels).float()
        ).item()
        self.assertAlmostEqual(bce_from_logits(logits, labels), expected)
        self.assertAlmostEqual(bce_from_logits(np.zeros(2, dtype=np.float32), np.array([0, 1])), 0.6931471805599453)


if __name__ == "__main__":
    unittest.main()
