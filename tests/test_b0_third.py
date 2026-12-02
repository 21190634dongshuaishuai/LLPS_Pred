import unittest

import numpy as np
import torch
from sklearn.metrics import auc, precision_recall_curve

from b0_second_train import B0Direct
from b0_third_train import EarlyStopper, auprc_score, evaluate_split, original_weighted_bce


class ThirdB0Tests(unittest.TestCase):
    def test_auprc_uses_trapezoidal_pr_area(self):
        labels = np.array([0, 0, 1, 1])
        probability = np.array([0.1, 0.4, 0.35, 0.8])
        precision, recall, _ = precision_recall_curve(labels, probability)
        self.assertAlmostEqual(auprc_score(labels, probability), float(auc(recall, precision)))
        self.assertTrue(np.isnan(auprc_score(np.ones(3), probability[:3])))

    def test_original_weighted_bce_matches_average_original_losses(self):
        rows = [
            {"original_id": "a", "original_observation_weight": 0.5},
            {"original_id": "a", "original_observation_weight": 0.5},
            {"original_id": "b", "original_observation_weight": 1.0},
        ]
        self.assertAlmostEqual(original_weighted_bce(rows, np.array([2.0, 4.0, 9.0])), 6.0)

    def test_step_zero_is_not_selected_and_best_weights_restore(self):
        model = torch.nn.Linear(1, 1)
        stopper = EarlyStopper(2)
        with torch.no_grad():
            model.weight.fill_(0.0)
        self.assertFalse(stopper.update(0, 0.99, model))
        with torch.no_grad():
            model.weight.fill_(1.0)
        self.assertFalse(stopper.update(100, 0.80, model))
        with torch.no_grad():
            model.weight.fill_(2.0)
        self.assertFalse(stopper.update(200, 0.70, model))
        self.assertTrue(stopper.update(300, 0.60, model))
        self.assertEqual(stopper.best_step, 100)
        stopper.restore(model)
        self.assertEqual(model.weight.item(), 1.0)
        self.assertFalse(model.training)

    def test_evaluation_restores_training_mode(self):
        model = B0Direct(5)
        model.train()
        rows = [
            {"original_id": "a", "label": 0, "true_point": True, "original_observation_weight": 1.0},
            {"original_id": "b", "label": 1, "true_point": False, "original_observation_weight": 1.0},
        ]
        inputs = [torch.zeros(2, 1), torch.zeros(2, 3), torch.zeros(2, 1)]
        metrics, logits = evaluate_split(model, inputs, rows, "validation")
        self.assertTrue(model.training)
        self.assertEqual(logits.shape, (2,))
        self.assertIn("validation_true_auprc", metrics)
        self.assertIn("validation_expanded_original_weighted_bce", metrics)


if __name__ == "__main__":
    unittest.main()
