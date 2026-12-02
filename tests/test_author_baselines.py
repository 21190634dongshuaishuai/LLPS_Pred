import unittest

import numpy as np
import torch

from author_baselines import llpsense_conditions, probabilities_to_logits, rnapsec_feature_columns
from author_llpsense_embed import author_mean_pool


class AuthorBaselineTests(unittest.TestCase):
    def test_llpsense_condition_order(self):
        sample = {
            "temp": 1, "conc": 2, "pH": 3, "cagent": np.arange(4, 10),
            "salt": np.arange(10, 13), "glyc": 13,
        }
        np.testing.assert_array_equal(llpsense_conditions(sample), np.arange(1, 14))

    def test_author_pooling_includes_eos_but_not_padding(self):
        hidden = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [100.0, 100.0]]])
        mask = torch.tensor([[1, 1, 1, 0]])
        result = author_mean_pool(hidden, mask)
        torch.testing.assert_close(result, torch.tensor([[3.0, 4.0]]))

    def test_rnapsec_feature_width_and_groups(self):
        columns = (
            ["rnapsec_all_col_idx"]
            + ["protein_" + str(i) for i in range(29)]
            + ["rna_" + str(i) for i in range(97)]
            + ["rna_conc_log", "protein_conc_log", "pH", "temp", "ionic_strength"]
            + ["mor_label", "protein_sequence", "rna_sequence", "protein_name", "aa_label", "aa_rna_label"]
        )
        selected = rnapsec_feature_columns(columns)
        self.assertEqual(len(selected), 131)
        self.assertEqual(selected[-5:], ["rna_conc_log", "protein_conc_log", "pH", "temp", "ionic_strength"])

    def test_probability_logits(self):
        probabilities = np.array([0.25, 0.5, 0.75])
        np.testing.assert_allclose(1 / (1 + np.exp(-probabilities_to_logits(probabilities))), probabilities)


if __name__ == "__main__":
    unittest.main()
