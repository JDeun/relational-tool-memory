"""Tests for causal access, clipped readout, regularization and candidate gates."""

import unittest

import numpy as np
import rtm_carry_online_current_trust_revise_score as score

train = score.train


class Revise(unittest.TestCase):
    def test_delay_and_future(self):
        base = np.full((1, 1, 64), 0.25)
        full = 1 - base
        step = np.array([[4]])
        raw = np.ones((1, 1))

        def run(q):
            x, f, active = train.features(base, q, step, step - 1, raw)
            return score.predict(x, raw, True, np.full(16, -0.02), active, base, f)

        a, y = run(full)
        np.testing.assert_array_equal(a[..., :6], 0.0)
        np.testing.assert_array_equal(y[..., :6], base[..., :6])
        self.assertGreater(y[0, 0, 6], 0.25)
        full[..., 12:] = 0.05
        other, z = run(full)
        np.testing.assert_array_equal(a[..., :12], other[..., :12])
        np.testing.assert_array_equal(y[..., :12], z[..., :12])
        self.assertFalse(np.allclose(y, z))

    def test_limits_and_removal(self):
        base = np.zeros((1, 1, 64))
        step = np.zeros((1, 1))
        x, f, active = train.features(base, base + 1, step, step, step)
        for v, target in [(-3.0, 0.0), (-0.5, 0.5), (2.0, 1.0)]:
            theta = np.array([v, 0, 0, 1, 1, 1])
            a, _ = score.predict(x, step, False, theta, active, base, f)
            np.testing.assert_array_equal(a[..., 2:], target)

    def test_reference_solution(self):
        rng = np.random.default_rng(2474)
        d = rng.normal(size=21)
        y = rng.normal(size=21)
        x = rng.normal(size=(21, 6))
        design = np.vstack((x * d[:, None], 0.1 * np.linalg.norm(d) * np.eye(6)))
        theta = np.linalg.lstsq(design, np.r_[y, np.zeros(6)], rcond=None)[0]
        np.testing.assert_allclose(train.solve(x, d, y), theta, atol=1e-12, rtol=0)

    def test_gate(self):
        g = {k: {m: {"bounds": [0.01, 0.04]} for m in score.TARGET} for k in score.MAIN}
        p = {k: {"mean": 0.0} for k in score.PROTECT}
        self.assertTrue(score.decide(g, p))
        for k in score.MAIN:
            for m in score.TARGET:
                g[k][m]["bounds"][0] = 0.0
                self.assertFalse(score.decide(g, p))
                g[k][m]["bounds"][0] = 0.01
        for k in score.PROTECT:
            p[k]["mean"] = -1e-9
            self.assertFalse(score.decide(g, p))
            p[k]["mean"] = 0.0


if __name__ == "__main__":
    unittest.main()
