import unittest

import numpy as np
import rtm_repair_memodaydory_cedarvaleswift as w


def brute(st, signs, channel, curve, horizon, best):
    p = w.u.mode(st)
    base = np.interp(p[1], w.GRID, curve)
    if horizon == 1:
        return base
    vals = []
    for c in channel:
        per_action = []
        for bit in (0, 1):
            per_action.append(
                sum(
                    (p @ ev)
                    * brute(
                        w.u.step(st, ev, [*signs, bit]),
                        [*signs, bit],
                        channel,
                        curve,
                        horizon - 1,
                        best,
                    )
                    for ev in c
                )
            )
        vals.append(max(per_action) if best else np.mean(per_action))
    return base + np.mean(vals)


class TestTree(unittest.TestCase):
    def test_order(self):
        s = np.arange(1, 37, dtype=float).reshape(3, 3, 2, 2)
        s /= s.sum()
        bank = np.array([[[0.2, 0.8], [0.8, 0.2]], [[0.64, 0.36], [0.36, 0.64]]])
        ch = bank[0]
        curve = np.maximum(w.GRID, 1 - w.GRID)
        for n in (0, 3, 4, 5, 15, 16, 17, 18, 20):
            l = [1] * n
            states = w.y.first(s, l, ch)
            base, top = w.triple(states, l)
            b, t = w.direct(states, l)
            np.testing.assert_allclose(b, base, atol=1e-12, rtol=0)
            np.testing.assert_allclose(t, top, atol=1e-12, rtol=0)
            if n in (0, 4, 17):
                score = w.scores(s, l, curve, bank, ch)
                for i in (0, 1):
                    for j in (0, 1):
                        expected = sum(
                            (w.u.mode(s) @ ev)
                            * brute(states[2 * i + q], [*l, i], bank, curve, 3, j == 0)
                            for q, ev in enumerate(ch)
                        )
                        self.assertAlmostEqual(score[j, i], expected, places=11)

    def test_live(self):
        seed = 260566001
        params = w.x.fit(seed)
        for k in (2, 5):
            row = w.x.compare(seed, k, *params, w.ARMS, w.choose, "full")
            self.assertEqual(row["diag"]["live"], 21)
