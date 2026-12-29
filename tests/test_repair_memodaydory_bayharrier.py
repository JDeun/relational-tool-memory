import unittest

import numpy as np
import rtm_repair_memodaydory_bayharrier as m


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
        self.assertIs(m.source.fit.base, m.base)
        self.assertTrue(
            all(
                hasattr(m.source, k)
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
        for i in range(3):
            vals = [m.run.decode(t) for t in m.proposals(q, q, 2, 3, True, i)]
            self.assertTrue(all(np.isclose(t.sum(), 1) for t in vals))
            self.assertAlmostEqual(vals[7][0], vals[8][0])
            self.assertAlmostEqual(vals[7][0] - q[0], 0.8 * 0.25 * 0.2 * int(i > 0))
            np.testing.assert_allclose(vals[0], q)
            np.testing.assert_allclose(vals[3], vals[2 if i < 2 else 1])

    def test_leader_discordance(self):
        x = np.array([0.1, 0.4, 0.3, 0.2])
        for j in [1, 2, 3]:
            for i in [0, 1, 2]:
                v = [m.run.decode(t) for t in m.proposals(x, x, j, 2, True, i)]
                np.testing.assert_allclose(
                    v[0] - v[3],
                    (int(j == 1) - int(i < 2)) * (v[2] - v[1]),
                    atol=1.0e-14,
                    rtol=0.0,
                )
                self.assertTrue(
                    all(
                        np.allclose(m.run.decode(t), x)
                        for t in m.proposals(x, x, j, 2, False, i)
                    )
                )

    def test_crosses(self):
        p = np.array([0.1, 0.2, 0.3, 0.4])
        self.assertTrue(m.crosses(p, 3, 0.1, 0.3))
        self.assertFalse(m.crosses(p, 3, 0.4, 0.29))
        self.assertFalse(m.crosses(p, 2, 0.2, 0.25))
        self.assertFalse(m.crosses(p, 3, 0.0, 0.4))
