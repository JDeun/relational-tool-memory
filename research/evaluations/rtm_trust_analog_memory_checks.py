"""R1820. Retrieval invariants and an independent penalized loss calculation."""

import unittest

import numpy as np
import rtm_trust_analog_memory as mem


class Retrieval(unittest.TestCase):
    def test_ties_and_exclusions(self):
        bank = np.zeros((896, 16))
        ix, d = mem.retrieve(bank, bank, True)
        for i in (0, 177, 498, 895):
            candidates = np.flatnonzero(
                (mem.FAMILY != mem.FAMILY[i])
                & (mem.EVENT % 7 == 0)
                & (mem.EVENT // 224 % 2 == 0)
            )
            np.testing.assert_array_equal(ix[i], candidates[:7])
        self.assertEqual(d.max(), 0.0)

    def test_brute_force(self):
        rng = np.random.default_rng(182001)
        bank = rng.random((896, 16))
        query = rng.random((17, 16))
        ids, d = mem.retrieve(query, bank, False)
        for i, x in enumerate(query):
            order = np.argsort(((x - bank) ** 2).sum(1))
            groups = {}
            for j in order:
                groups.setdefault(mem.GROUP[j], j)
            np.testing.assert_array_equal(ids[i], list(groups.values())[:7])
        np.testing.assert_allclose(mem.weights(d).sum(1), 1)

    def test_strength(self):
        rng = np.random.default_rng(182002)
        u = rng.normal(size=(2, 7)) * 0.2
        m = rng.random(7)
        y = rng.integers(0, 2, 7)
        p = np.array([[0.9], [0.1]])
        w = mem.weights(rng.random((1, 7)))[0]
        g = (p * (y - m - u) * u).sum(0)
        d = (p * u**2).sum(0)
        for cap in (1.0, 1.5, 2.0):
            h = mem.strength(g, d, w, cap)

            def risk(v):
                return (w * p * (y - m - v * u) ** 2).sum() + 0.01 * (v - 1) ** 2

            self.assertLessEqual(
                risk(h), min(map(risk, np.linspace(0, cap, 1001))) + 1e-12
            )
        self.assertEqual(mem.strength(0 * g, 0 * d, w, 1.5), 1.0)
