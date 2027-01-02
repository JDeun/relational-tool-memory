import unittest

import numpy as np
import rtm_repair_memodaydory_dunewoodlark as t


class Design(unittest.TestCase):
    def test_gain(self):
        for w in [np.ones(13), np.arange(1.0, 14.0) ** 3]:
            w = w / w.sum()

            def cost(v):
                return np.mean((t.DESIGN**2) @ v - (t.DESIGN @ v) ** 2)

            for d, v in zip(t.DESIGN, t.reduce(w), strict=True):
                a = t.echo.add(w, d, 1)
                b = t.echo.add(w, d, 0)
                p = d @ w
                self.assertAlmostEqual(
                    v, cost(w) - p * cost(a) - (1.0 - p) * cost(b), places=12
                )

    def test_undo(self):
        for z in range(207556001, 207556006):
            _, _, a, b, _ = t.echo.world(z, 48)
            old, w, _, X, y = t.echo.reviewed(z, a, b, t.design)
            np.testing.assert_allclose(
                t.versions(w, old, X, y)["undo"], w, rtol=0.0, atol=1.0e-13
            )

    def test_replay(self):
        s = 207556007
        coef = t.echo.head.a.c.fit(s + 50)
        r = t.echo.sensors.learn(s)
        for k in (0, 7):
            row = t.trial(s + 100 * k, k, coef, r, 48)
            self.assertEqual(row["info"]["echo"][9], 16)
            self.assertFalse(any(row["info"]["safeundo"]))
