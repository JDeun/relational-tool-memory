import unittest

import numpy as np
import rtm_repair_memodaydory_russetprinia as m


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

    def test_equal_mass(self):
        q = np.array([0.1, 0.2, 0.3, 0.4])
        vals = [m.run.decode(t) for t in m.proposals(q, q, 3, 2, True, 0.15)]
        self.assertTrue(all(np.isclose(t.sum(), 1) for t in vals))
        for i in (4, 6, 8):
            self.assertAlmostEqual(vals[i][0], vals[i + 1][0])
        self.assertAlmostEqual(vals[8][0] - q[0], 0.8 * 0.75 * 0.3)
        np.testing.assert_allclose(
            vals[0] - q,
            0.8 * 0.15 * 0.4 * np.array([1.0, 0.0, 0.0, -1.0]),
            rtol=0.0,
            atol=1.0e-14,
        )
        self.assertTrue(
            all(
                np.allclose(m.run.decode(t), q)
                for t in m.proposals(q, q, 3, 2, False, 0.15)
            )
        )

    def test_crosses(self):
        p = np.array([0.1, 0.2, 0.3, 0.4])
        self.assertTrue(m.crosses(p, 3, 0.1, 0.3))
        self.assertFalse(m.crosses(p, 3, 0.4, 0.29))
        self.assertFalse(m.crosses(p, 2, 0.2, 0.25))
        self.assertFalse(m.crosses(p, 3, 0.0, 0.4))
