import unittest

import numpy as np
import rtm_repair_auditstop_score as s


class Grid(unittest.TestCase):
    def setUp(self):
        items = [r for d in range(15) for r in s.p.states(d)]
        self.f = {
            "states": np.array(items),
            "actions": np.zeros((len(items), 2), int),
            "keep": np.full(len(items), 0.5),
            "schedules": np.zeros((15, 2), int),
            "cost": np.array(0.01),
        }

    def test_chance(self):
        z = s.evaluate(self.f, [0, 1])
        np.testing.assert_allclose(z["accuracy"], 0.8)
        np.testing.assert_allclose(z["uses"][3], 0.365 * 3)
        np.testing.assert_allclose(z["net"][4], 0.8)

    def test_reject(self):
        with self.assertRaises(ValueError):
            s.evaluate(self.f, [1.1])

    def test_split(self):
        self.assertEqual(s.options((2, 2, 2, 0, 0), self.f, 0)[3], 2)
        self.assertEqual(s.options((4, 3, 3, 0, 0), self.f, 0)[3], 0)
