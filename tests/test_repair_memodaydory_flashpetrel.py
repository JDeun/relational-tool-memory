import unittest

import numpy as np
import rtm_repair_memodaydory_flashpetrel as f


class Budget(unittest.TestCase):
    def test_equal(self):
        rng = np.random.default_rng(735)
        arms, t = f.o.fixture(rng, 2, 24)
        ids = f.draw(rng, t, 2)
        data = f.evaluate(rng, arms, t, ids)
        for x in data.values():
            for j in (0, 1):
                for m in (0, 1):
                    self.assertLessEqual(x[j][m][0], data["oracle"][j][m][0] + 1e-8)
        self.assertEqual(data["random"][1], data["joint"][1])
        base, g = f.gains(t)
        a = f.effects(f.decisions(t), t)
        np.testing.assert_allclose(base, a[:, :, 0, 0], atol=1e-12)
        np.testing.assert_allclose(g, a[:, :, 1:, 0] - base[:, :, None], atol=1e-12)

    def test_fixed(self):
        p = f.allocate(np.zeros((2, 16, 4)), np.zeros((4, 16), int))
        np.testing.assert_equal(p[:, :, :6], 1)
        np.testing.assert_equal(p[:, :, 6:], 0)
