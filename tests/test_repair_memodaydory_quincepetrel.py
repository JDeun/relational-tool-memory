import unittest

import numpy as np
import rtm_repair_memodaydory_quincepetrel as m


class SingleSwitch(unittest.TestCase):
    def test_paths(self):
        self.assertTrue(all(len(set(x)) == 3 for x in m.paths()))
        for x in zip(*m.paths(), strict=True):
            self.assertEqual(set(x), set(range(23, 35)))

    def test_same(self):
        a = np.array([[[True, False], [True, True]], [[False, True], [True, True]]])
        out = [a, a.copy()]
        req = [np.array([0, 1]), np.array([0, 0])]
        self.assertEqual(m.contrast(out, req, 0, 1), [1, 0, 0, 0, 0, 0])
        out[1][0] = out[1][0, ::-1].copy()
        self.assertEqual(m.contrast(out, req, 0, 1), [1, 2, 1, 1, 1, 1])

    def test_codes(self):
        self.assertEqual(tuple(m.run.CODES), ("ee", "eh", "he", "hh"))
        self.assertIs(m.run.fit.base, m.base)
        self.assertTrue(
            all(
                hasattr(m.run, k)
                for k in [
                    "anticipate",
                    "request",
                    "advance",
                    "restart",
                    "Bank",
                    "split",
                    "choose",
                    "decode",
                    "update",
                ]
            )
        )

    def test_contribution(self):
        a, b = m.contributions([0.1, 0.2, -0.2, -0.4])
        self.assertAlmostEqual(a + b, -0.5)
