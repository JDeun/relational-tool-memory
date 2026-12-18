"""Check preservation of verified evidence and trust propagation."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_propagate_score as run

fit = run.fit
data = fit.data


class Propagate(unittest.TestCase):
    def test_support(self):
        laws = data.priors()
        for slot in range(4):
            for bit in range(2):
                p = laws[:, slot, bit]
                np.testing.assert_allclose(
                    p @ data.mix.MASKS[:, slot], bit, rtol=0, atol=1e-14
                )
                for j in range(8):
                    if j != slot:
                        self.assertAlmostEqual(
                            p[0] @ data.mix.MASKS[:, j], 0.1, places=13
                        )

    def test_delay_and_enumeration(self):
        steps = np.arange(3, 64, 8)
        counts = 2 ** np.searchsorted(steps, np.arange(64), side="right")
        rng = np.random.default_rng(262801)
        tree = rng.random((2, counts.sum()))
        laws = data.priors()
        received = np.array([0, 128, 67])
        chosen = np.tile([0, 0, 2, 1], (3, 1))
        wrong = np.tile([1, 1, 0, 1], (3, 1))
        b = np.ones((3, 64)) * 0.37
        q, _ = data.forecasts(tree, laws, 0, steps, received, chosen, wrong, b)
        np.testing.assert_array_equal(q[0, :, : steps[-1]], q[1, :, : steps[-1]])
        for j, t in enumerate(steps[:4]):
            np.testing.assert_array_equal(q[:, j, : t + 2], 0.37)
            for at in (t + 2, 63):
                k = counts[at]
                pos = (np.arange(256) ^ received[2]) % k + counts[:at].sum()
                log, p = tree[:, pos]
                w = laws[:, chosen[2, j], wrong[2, j]] * np.exp(log)
                np.testing.assert_allclose(
                    q[2, j, at], (w @ p) / w.sum(1), atol=1e-13, rtol=0
                )

    def test_projection(self):
        rng = np.random.default_rng(262802)
        a = rng.normal(size=(100, 2)) * 3
        w = fit.simplex(a)
        np.testing.assert_allclose(w.sum(-1), 1, rtol=0, atol=1e-14)
        for vertex in [[0, 0], [0, 1], [1, 0]]:
            self.assertLessEqual(
                ((a - w[:, :2]) * (vertex - w[:, :2])).sum(1).max(), 1e-12
            )
        np.testing.assert_array_equal(fit.simplex(w[:, :2]), w)

    def test_outside(self):
        b = np.array([0.3, 0.7, 0.3, 0.7])
        f = 1 - b
        flags = run.outside(b, f, np.array([0.2, 0.75, 0.3, 0.5]))
        np.testing.assert_array_equal(flags, [True, True, False, False])


if __name__ == "__main__":
    unittest.main()
