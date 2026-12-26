import unittest

import numpy as np
import rtm_repair_memopolar_policy as p


def case(d):
    a = np.zeros((4, 25, 1024, 2))
    a[0, : len(d), 0, 0] = d
    z = np.zeros((512, 4))
    return p.assemble(
        {"logits": a, "off": np.zeros((1024, 2)), "sideLogit": np.zeros((4, 1024, 2))},
        z,
        z,
    )[0, 0]


class TestChoices(unittest.TestCase):
    def test_equivalence(self):
        rng = np.random.default_rng(340)
        for _ in range(8):
            a, b, c, d, l, r = rng.normal(size=6)
            m = case([a, b, c, d, l, r])
            self.assertAlmostEqual(m[0], (m[18] - m[19]) / 2)
            self.assertAlmostEqual(m[1], a - l - r)
            x = case([c, d, a, b, 0, r])
            self.assertAlmostEqual(m[0], -x[0])
            y = case([d, c, b, a, 0, 0])
            self.assertAlmostEqual(m[0], y[0])

    def test_only_here(self):
        v = case([9, 4, 7, 6, 2, 1])
        np.testing.assert_array_equal(v[:8], [1, 6, 9, 9, 3, 2, 1, 0])
        np.testing.assert_array_equal(v[8:17], 0)
        with self.assertRaises(ValueError):
            p.policy({}, [], [])
