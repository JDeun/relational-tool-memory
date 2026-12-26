import unittest

import numpy as np

from research.runtime.rtm_protected_proposal import project_revision


class ProtectedTest(unittest.TestCase):
    def test_nearest(self):
        c, x, u, v = np.random.default_rng(5506).random((4, 128))
        z = project_revision(c, x, u, v)
        grid = np.linspace(0, 1, 10001)[:, None]
        ok = np.ones((len(grid), len(x)), bool)
        for s in (u, v, (u + v) / 2):
            self.assertTrue(((z - s) ** 2 <= (c - s) ** 2 + 1e-14).all())
            ok &= (grid - s) ** 2 <= (c - s) ** 2
        best = np.min(np.where(ok, abs(grid - x), np.inf), axis=0)
        self.assertTrue((abs(z - x) <= best + 1e-13).all())

    def test_veto_and_reuse(self):
        np.testing.assert_allclose(
            project_revision(0.5, 0.9, [0.2, 0.6, 0.8], [0.8, 0.8, 0.8]),
            [0.5, 0.7, 0.9],
        )
        np.testing.assert_allclose(
            project_revision(0.5, 0.1, [0.8, 0.4, 0.2], [0.2, 0.2, 0.2]),
            [0.5, 0.3, 0.1],
        )

    def test_symmetry(self):
        c, x, u, v = np.random.default_rng(5516).random((4, 256))
        z = project_revision(c, x, u, v)
        np.testing.assert_array_equal(z, project_revision(c, x, v, u))
        np.testing.assert_allclose(
            1 - z, project_revision(1 - c, 1 - x, 1 - u, 1 - v), atol=1e-14, rtol=0
        )
        with self.assertRaises(ValueError):
            project_revision(0.5, 0.5, np.nan, 0.2)
