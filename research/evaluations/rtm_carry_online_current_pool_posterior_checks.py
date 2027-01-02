"""Check nonanticipation and dynamic response features without any development labels."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_posterior_score as run

post = run.fit.post


class Posterior(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(261601)
        self.steps = np.arange(3, 64, 8)
        counts = 2 ** np.searchsorted(self.steps, np.arange(64), side="right")
        self.tree = self.rng.random((2, counts.sum()))
        self.prior = self.rng.random(256)
        self.prior /= self.prior.sum()

    def test_hidden_bits(self):
        ids = np.array([0, *2 ** np.arange(8)])
        x, n = post.current(self.tree, self.prior, 0, self.steps, ids)
        self.assertGreater(n, 0)
        for k, t in enumerate(self.steps):
            np.testing.assert_array_equal(x[k + 1, :, :t], x[0, :, :t])
            self.assertGreater(abs(x[k + 1, :, t] - x[0, :, t]).max(), 1e-9)
        for k, t in enumerate(self.steps[:4]):
            np.testing.assert_array_equal(x[:, k, :t], 0.0)

    def test_flat_likelihood(self):
        self.tree[0] = 0
        x, _ = post.current(self.tree, self.prior, 0, self.steps, np.array([17, 83]))
        for k, t in enumerate(self.steps[:4]):
            p = self.prior[((np.arange(256) >> k) & 1) == 1].sum()
            np.testing.assert_allclose(x[:, k, t:, 0], p, rtol=0, atol=1e-14)

    def test_first_bit(self):
        t = self.steps[0]
        self.tree[0, t : t + 2] = [0, np.log(2)]
        x, _ = post.current(
            self.tree, np.full(256, 1 / 256), 0, self.steps, np.array([0, 1])
        )
        np.testing.assert_allclose(x[:, 0, t, 0], [2 / 3, 1 / 3], atol=1e-14)
        np.testing.assert_allclose(
            x[:, 0, t, 1:], self.tree[1, [t, t + 1]][[[0, 1], [1, 0]]]
        )

    def test_static_equivalence(self):
        x = self.rng.normal(size=(24, 12, 14))
        v = self.rng.normal(size=(24, 4))
        w = self.rng.normal(size=56)
        repeated = np.broadcast_to(v[:, None, :], (24, 12, 4))
        np.testing.assert_array_equal(
            run.fit.interactions(x, repeated), run.fit.base.interactions(x, v)
        )
        np.testing.assert_allclose(
            run.fold(x, repeated, w), run.run.fold(x, v, w), rtol=0, atol=1e-12
        )


if __name__ == "__main__":
    unittest.main()
