"""Check the clipped optimum, information nesting and joint bound on small examples."""

import unittest

import numpy as np
import rtm_carry_online_current_trust_bounds as bound


class ScalarBounds(unittest.TestCase):
    def test_clipping(self):
        a = bound.optimal(
            np.array([2.0, -2.0, 1.0, 0.0]), np.array([1.0, 1.0, 2.0, 0.0])
        )
        np.testing.assert_array_equal(a, [1.0, 0.0, 0.5, 1.0])

    def test_single_group(self):
        b = np.zeros((1, 2, 4))
        f = np.ones_like(b)
        y = np.array([[0, 0, 1, 0]])
        w = np.array([0.75, 0.25])
        common = np.zeros((1, 2), int)
        data, terms = bound.analyze(
            b, f, y, y >= 0, w, [common] * 5, np.stack([b, f]), ["none", "full"]
        )
        self.assertEqual(data["bounds"]["common"]["risk"], 0.1875)
        self.assertEqual(data["bounds"]["request"]["risk"], 0.0)
        self.assertEqual(bound.risk(terms, 0.25), 0.1875)

    def test_opposing_objectives(self):
        # Perfect performance on either mask in isolation is incompatible.
        p = np.array([[[[0.0]]], [[[0.0]]], [[[1.0]]]])
        q = np.ones_like(p)
        r = bound.joint(p, q, 0.0, 0.0, np.zeros((1, 1), int))
        self.assertEqual(r["weight"], 0.5)
        self.assertEqual(r["upper"], -0.25)
        self.assertEqual(r["witness"], -0.25)

    def test_prefix(self):
        flips = np.array([[0, 1, 2, 3]])
        stop = np.zeros_like(flips)
        wrong = flips % 2
        x = np.zeros((1, 4, 4, 2, 8))
        keys = bound.partitions(x, stop, wrong, flips)
        self.assertEqual([len(np.unique(k)) for k in keys], [1, 2, 2, 2, 4])
        x[0, 2, 0, 0, 0] = 0.2
        with self.assertRaises(AssertionError):
            bound.partitions(x, stop, wrong, flips)


if __name__ == "__main__":
    unittest.main()
