import unittest

import numpy as np
import rtm_dispatch_hidden as hidden
import rtm_dispatch_hidden_verify as validation
import rtm_dispatch_mirror as mirror
import rtm_dispatch_witness_score as score


class Evidence(unittest.TestCase):
    def test_certifies_both_orientations(self):
        v = mirror.solve()
        np.testing.assert_array_equal(v["bound10000"], [3600, 3600, 5150, 5150])
        for w in (0, 7, 35, 70):
            np.testing.assert_array_equal(
                v["attained"] @ [17, w, 70 - w, 13], v["bound10000"]
            )

    def test_no_orientation_clue(self):
        rng = np.random.default_rng(99)
        costs = rng.random((2, 9, 2, 4, 48, 4, 4))
        mass = score.task.weights(score.plan.p.Q)
        fixed = score.weighted(costs, mass, 0.5)
        swapped = score.weighted(costs[:, :, ::-1], mass, 0.5)
        np.testing.assert_allclose(fixed, swapped, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            fixed,
            (score.weighted(costs, mass, 0) + score.weighted(costs, mass, 1)) / 2,
            atol=1e-12,
            rtol=0,
        )

    def test_strict_crossing(self):
        pair = np.full((2, 9, 5, 24), 0.4375)
        pair[:, 0] -= 0.3775 / 8
        pair[:, 1] += 0.001
        out = score.metrics(pair, np.zeros((2, 9, 5, 4)))
        np.testing.assert_array_equal(out["minimum"][:, 0], 9)
        np.testing.assert_array_equal(out["minimum"][:, 1:], -1)
        np.testing.assert_allclose(out["shared"][:, 0, :, 1], out["local"][:, :, 1])

    def test_paired_hidden_probe(self):
        x = hidden.center(np.random.default_rng(18).normal(size=(104, 50)))
        s, w = hidden.ridge(x, 1)
        alt, b = hidden.ridge(x, -1)
        np.testing.assert_allclose(s, -alt)
        np.testing.assert_allclose(w, -b)
        self.assertLess(validation.verify(x, w, s, 1), 1e-10)
        with self.assertRaises(ArithmeticError):
            validation.verify(x, w, s + 0.01, 1)

    def test_reference(self):
        np.testing.assert_array_equal(score.witness(), np.tile([0, 1], (4, 1)))
        v = {"double": np.array([[0, 1], [2, 0]])}
        np.testing.assert_array_equal(score.targeted(v)[..., 2], 0)
