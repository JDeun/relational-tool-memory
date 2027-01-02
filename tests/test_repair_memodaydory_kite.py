import unittest

import rtm_repair_memodaydory_kite as k


class Kite(unittest.TestCase):
    def test_swapped(self):
        self.assertEqual(
            k.swap([[1, 2, 3, 4], [3, 2, 1, 4]], [[0, 0, 5, 6], [1, 2, 7, 8]]),
            [[1, 2, 5, 6], [3, 2, 7, 8]],
        )

    def test_blind(self):
        rows = [[*u, *([sign] * 8)] for u in k.f.w.CONTROLS for sign in (-1, 1)]
        fit = k.f.w.fit({"rows": rows, "seed": 999})
        for key in ("product", "cells", "hidden", "independent"):
            plans = k.device_plan(fit, k.F(1, 2), key)
            self.assertEqual(plans, [[0, 1, *([0] * 7)]] * 64)

    def test_fresh(self):
        params = {"mid": k.r.parameters(1754198)}
        stack = k.r.a.t.make(1754199)
        rows, _, _ = k.neural(stack, params, k.F(1, 2), "fresh")
        self.assertEqual(rows[::2], rows[1::2])

    def test_different(self):
        with self.assertRaises(ValueError):
            k.compile_one({"seed": 1}, {"device": 2})
