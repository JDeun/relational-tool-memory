import unittest

import numpy as np
import rtm_repair_memodaydory_heatherpointtern as y


class TestCompression(unittest.TestCase):
    def test_affine(self):
        state = y.compact(np.arange(1, 25, dtype=float).reshape(2, 3, 2, 2) / 300)
        ev = np.array([0.26, 0.74])
        signs = [1, 1, 0, 0, 1, 0, 1]
        left = y.step(state, ev, signs, 0)
        right = y.step(state, ev, signs, 1)
        mid = y.step(state, ev, signs, 0.4)
        ref = y.external(state, ev, signs, 0.4)
        for i in range(2):
            np.testing.assert_allclose(
                0.6 * left[i] + 0.4 * right[i], mid[i], atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(mid[i], ref[i], atol=1e-12, rtol=0)

    def test_policy(self):
        seed = 254966001
        counts = y.m.train(seed, y.z.Clock)
        traces = y.w.training(seed, counts)
        alpha = y.fit_gate(traces)
        self.assertTrue(0 <= alpha <= 1)
        table = y.c.table(traces, counts)
        row = y.validate(seed, 7, counts, alpha, y.j.FIXED, table)
        self.assertEqual(row["diag"]["revision"], 3)
        self.assertEqual(row["scores"]["direct"], row["scores"]["memory"])
