"""Validate prefix likelihoods against exact path enumeration."""

import unittest

import numpy as np
import rtm_carry_delivery_persistence_score as score

policy = score.policy
run = policy.run


class PersistenceTests(unittest.TestCase):
    def test_path_sums(self):
        t = np.arange(7, 64, 8)[None, :]
        counts = 2 ** (np.arange(64)[:, None] >= t).sum(1)
        start = counts.cumsum() - counts
        x = np.random.default_rng(1991).normal(size=(2, counts.sum()))
        prob = policy.posterior(x, t)
        priors = run.priors()[[3, 4]]
        for step, n in enumerate(counts):
            chosen = n // 2
            idx = start[step] + chosen
            mass = np.exp(x[0, start[step] + ((chosen ^ run.IDS) % n)])
            for row in range(17):
                if row > 2 * int(np.log2(n)):
                    self.assertTrue(np.isnan(prob[row, idx]))
                    continue
                mask = 1 if row == 0 else run.MASKS[:, (row - 1) // 2] == (row - 1) % 2
                likelihood = priors @ (mass * mask)
                self.assertAlmostEqual(
                    prob[row, idx], likelihood[1] / likelihood.sum(), places=12
                )
        x[:, start[39] :] += np.arange(x.shape[1] - start[39]) % 5
        np.testing.assert_array_equal(
            policy.posterior(x, t)[:, : start[39]], prob[:, : start[39]]
        )

    def test_identical_and_channel(self):
        t = np.arange(0, 64, 8)[None, :]
        x = np.zeros((2, 8 * sum(2**k for k in range(1, 9))))
        prob = policy.posterior(x, t)
        self.assertTrue((prob[np.isfinite(prob)] == 0.5).all())
        q = policy.channel.intermediate()
        self.assertEqual(q.shape, (8, 2, 256))
        self.assertTrue((q >= 0).all())
        for i in range(8):
            for value in (0, 1):
                self.assertFalse(q[i, value, run.MASKS[:, i] != value].any())

    def test_expected_counts(self):
        num = np.array([[1, 0], [0, 0]])
        den = np.array([[1, 1], [1, 0]])
        a = score.ratio(num, den, np.eye(2))
        self.assertAlmostEqual(a["mean"], 1 / 3)
        self.assertEqual(a["expectedCount"], 3)
        np.testing.assert_allclose(a["bounds"], [0.0125, 0.4875])
