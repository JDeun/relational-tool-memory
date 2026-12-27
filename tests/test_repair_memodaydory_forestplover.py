import unittest

import numpy as np
import rtm_repair_memodaydory_forestplover as f


class Gradient(unittest.TestCase):
    def test_difference(self):
        p = np.array([0.61, 0.82, 0.31, 0.21, 0.48])
        z, d = f.density(p)
        np.testing.assert_allclose(z, f.g.truth((p[0], p[1], p[2:]))[0], atol=1.0e-12)
        for i, x in enumerate(np.eye(5) * 1.0e-6):
            np.testing.assert_allclose(
                (f.density(p + x)[0] - f.density(p - x)[0]) / 2.0e-6, d[i], atol=1.0e-10
            )

    def test_constraint(self):
        p = f.constrain(np.array([2.0, 0.0, 3.0, 2.0, -1.0]))
        self.assertAlmostEqual(float(p[2:].sum()), 1.0)
        self.assertGreater(float(p.min()), 0.0)
