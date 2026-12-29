import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodaydory_sandbarfinch as m


class Folding(unittest.TestCase):
    def test_symmetry(self):
        rng = np.random.default_rng(178956001)
        for arr in (np.eye(3), np.ones((3, 3)), rng.random((3, 3))):
            d = m.compile_table(SimpleNamespace(kernel=arr / arr.sum()))
            p = np.array([1.0, 0.0, 0.5, 0.75, 0.25])
            for u in (0.0, 1.0, 0.5):
                a = m.value(p, 1 - p, u, d)
                np.testing.assert_allclose(a, m.value(1 - p, p, u, d))
                if u == 0:
                    np.testing.assert_allclose(a, 1.0)

    def test_boundary(self):
        tr = m.c.fit(178956002)
        k = tr[1][2]
        dense = m.b.compile_table(k)
        p = np.linspace(-1, 1, 129)
        z = np.zeros((3, len(p)))
        rows = p, z, z
        for u in (0.0, 0.5, 1.0):
            np.testing.assert_allclose(
                m.score(rows, u, m.compile_table(k)),
                m.b.score(rows, u, dense),
                atol=2e-12,
            )

    def test_trial(self):
        tr = m.c.fit(178956003)
        for k in range(8):
            m.b.trial(178956101 + k, k, tr, m.compile_table(tr[1][2]), m.score, n=64)
