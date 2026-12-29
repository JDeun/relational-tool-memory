import unittest

import numpy as np
import rtm_repair_memodaydory_redwoodmartin as r


class Limit(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(len(r.GRID), 57)
        v = np.array([[0.1, 0.9], [0.3, 0.7]])
        u = np.array([0.8, 0.6])
        x = np.zeros(2, int)
        np.testing.assert_array_equal(r.adjust(v, u, x, -1), [[1, 0], [1, 0]])
        np.testing.assert_allclose(r.adjust(v, u, x, 0), v)

    def test_limit(self):
        trained = r.c.fit(171756001)
        param = r.calibrate(171756001, trained, 32)
        self.assertLessEqual(max(param[2], param[4]), param[0])
        for k in range(8):
            r.trial(171756101 + k, k, trained, param, 48)

    def test_monotone(self):
        trained = r.c.fit(171756002)
        data = [r.inputs(171756102, 2, 96, trained)[:3]]
        for k in ("joint", "independent"):
            risks = [r.risk(data, k, i) for i in range(len(r.GRID))]
            self.assertEqual(risks, sorted(risks, reverse=True))
