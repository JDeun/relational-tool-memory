import unittest

import numpy as np
import rtm_repair_memogatelearn_policy as p


class Gate(unittest.TestCase):
    def test_choose(self):
        adv = np.array(
            [[1.0, 2.0], [1.0, 1.0], [-1.0, -2.0], [1.0, -1.0], [1e-12, 0.0]]
        )
        np.testing.assert_array_equal(
            p.choose(adv, np.array([1, 0, -1])), [2, 0, 0, 1, 0]
        )
        np.testing.assert_array_equal(
            p.choose(adv, np.array([1, 0, 1])), [1, 1, 0, 1, 0]
        )
        np.testing.assert_array_equal(p.choose(adv, np.array([1, 1, 1])), 0)

    def test_mass(self):
        i, j, _ = p.audits()
        mass, value = p.training_mass(i, j)
        np.testing.assert_allclose((mass * value).sum(), 0, atol=1e-13)
        np.testing.assert_allclose(
            (mass * value * 2).sum((0, 1, 2)), [[0.29, 0], [0, -0.29]], atol=1e-12
        )

    def test_empty(self):
        d = {"profiles": p.src.TRUST, "testKey": np.zeros((64, 2, 2, 2, 2, 3, 19))}
        m = np.zeros((2, 3, 64, 2, 2, 2, 17))
        w, c = p.fit(d, {"margins": m, "vote": np.sign(m), "coef": np.zeros(171)})
        np.testing.assert_array_equal(w, 0)
        np.testing.assert_array_equal(c, 0)

    def test_display_flip(self):
        m = np.random.default_rng(279).normal(size=(3, 2, 3))
        np.testing.assert_array_equal(p.candidates(m), -p.candidates(-m))
