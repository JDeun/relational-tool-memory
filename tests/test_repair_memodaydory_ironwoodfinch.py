import unittest

import numpy as np
import rtm_repair_memodaydory_ironwoodfinch as e


class Widen(unittest.TestCase):
    def test_kernel(self):
        for w, k in zip(e.WIDTH, e.learn(175156001)):
            self.assertEqual(len(k), 2 * w + 1)
            self.assertAlmostEqual(sum(k), 1.0)

    def test_width(self):
        self.assertEqual(e.draw(np.random.default_rng(175156002), 0, 80).sum(), 0)

    def test_trial(self):
        trained = e.c.fit(175156003)
        param = e.learn(175156003)
        for k in range(8):
            result = e.trial(175156101 + k, k, trained, param[k // 2], 64)
            self.assertEqual(
                result["info"]["width"][1], 128 * (5 + 2 * e.WIDTH[k // 2])
            )
