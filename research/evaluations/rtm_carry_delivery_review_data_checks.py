"""R1911. Check that future receipts affect training costs but cannot enter decisions."""

import unittest

import numpy as np
import rtm_carry_delivery_review_data as data


class DecisionData(unittest.TestCase):
    def setUp(self):
        self.steps = np.arange(2, 64, 8)[None]
        self.start = self.steps[0, 3]
        counts = 2 ** np.searchsorted(self.steps[0], np.arange(64), side="right")
        self.offsets = np.array([0, counts.sum()])
        self.stop = counts[: self.start + 1].sum()
        rng = np.random.default_rng(1911)
        self.v = np.stack([rng.normal(size=counts.sum()), rng.random(counts.sum())])

    def inputs(self, v):
        main = data.run.integrate(v, self.steps, data.run.priors()[-1:])[0]
        p, z, loc = data.study.condition(v, self.steps, main)
        return data.features(v, self.steps, self.offsets, z, p, loc), p

    def test_future_exclusion(self):
        x, _ = self.inputs(self.v)
        self.v[0, self.stop :] *= -1
        self.v[1, self.stop :] = 1 - self.v[1, self.stop :]
        y, _ = self.inputs(self.v)
        np.testing.assert_array_equal(x, y)
        for j in range(3):
            np.testing.assert_array_equal(
                x[0, :, j, 0], x[0, np.arange(16) ^ (1 << (j + 1)), j, 0]
            )

    def test_training_cost(self):
        _, p = self.inputs(self.v)
        y = (np.arange(64) % 2)[None]
        original = 179
        cost, q = data.targets(p, self.steps, self.offsets, [original], y)
        expected = np.zeros_like(cost[0])
        weights = np.zeros(16)
        prior = data.run.priors()[-1]
        idx = data.run.indices(self.steps[0], 0, original)
        for m, w in enumerate(prior):
            group = (m ^ original) % 16
            weights[group] += w
            for j in range(4):
                pred = p[j, (m >> j) & 1, idx[m, self.start :]]
                expected[group, j] += w * ((pred - y[0, self.start :]) ** 2).sum()
        np.testing.assert_allclose(q[0], weights)
        np.testing.assert_allclose(cost[0] * q[0, :, None], expected)
