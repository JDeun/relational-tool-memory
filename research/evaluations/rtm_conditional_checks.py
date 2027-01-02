"""Checks for R789. Held-out labels, evidence direction and unseen cells."""

import unittest

import numpy as np
import rtm_conditional_trust as study
import torch


class ConditionalChecks(unittest.TestCase):
    def test_interpolation_and_empty_bin(self):
        train = np.array([[1, 0, 0.2, 0, 0], [1, 0, 0.8, 1, 0], [0.3, 0.3, 0.4, 1, 1]])
        test = np.array([[1, 0, 0.1, 0], [1, 0, 0.5, 0], [1, 0, 0.9, 0], [0.4, 0.3, 0.2, 1], [0.6, 0.5, 0.1, 2]])
        np.testing.assert_allclose(study.decision(train, test), [0, 0.5, 1, 0.2, 0.1], atol=1e-14, rtol=0)

    def test_strata(self):
        np.testing.assert_array_equal(
            study.regions(np.array([0, 0.05, 0.1, 0.3]), np.zeros(4), np.array([0.7, 0.8, 0.3, 0.9])), [0, 1, 2, 3]
        )

    def test_same_profile_and_future_independence(self):
        rng = torch.Generator().manual_seed(78901)

        def prob(*dims):
            m = torch.rand(*dims, generator=rng, dtype=torch.float64)
            return m / m.sum(-1, keepdim=True)

        a, c = prob(2, 7)
        rows = []
        for i in range(12):
            p = i % 3 + 1
            obs = prob(7, 16) * (((torch.arange(16) >> p) & 1) == i % 2)
            rows.append((obs, prob(7, 16), p, i % 2))
        replies = {4: 1, 9: 0}
        ledger = {i: (rows[i][2], v) for i, v in replies.items()}
        result = study.trace(a, c, rows, ledger)
        np.testing.assert_allclose(result, study.credit.trace(a, c, rows, replies), atol=1e-12, rtol=0)
        alt = study.trace(a, c, rows, ledger | {9: (2, 1)})
        np.testing.assert_array_equal(result[:9], alt[:9])
        self.assertGreater(np.abs(result[9] - alt[9]).max(), 1e-6)


if __name__ == "__main__":
    unittest.main()
