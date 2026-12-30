import unittest
from itertools import product

import numpy as np
import rtm_repair_memodaydory_moorlandshrike as x


class TestEffects(unittest.TestCase):
    def test_marginal(self):
        seed = 258366001
        counts, curves, widths = x.d.fit(seed)

        def verify(s, l, c, t, b, p):
            channel = t[0].sum(2)
            for horizon, calc in enumerate(
                x.forecast(s, l, channel, min(3, 23 - len(l)))
            ):
                for bit in (0, 1):
                    for y, ev in enumerate(channel):
                        q = []
                        for future in product((0, 1), repeat=horizon):
                            signs = l + [bit]
                            direct = x.u.step(s, ev, signs)
                            for item in future:
                                signs.append(item)
                                direct = x.u.step(direct, np.ones(2), signs)
                            q.append(x.u.mode(direct)[1])
                        self.assertAlmostEqual(
                            float(calc[bit, y]), float(np.mean(q)), places=12
                        )
            return x.pick(s, l, c, t, b, p)

        for k in (1, 6):
            _, diag = x.h.collect(seed, 4, k, counts, curves, verify)
            self.assertEqual(sum(r["available"] for r in diag), 66)
        self.assertEqual(
            x.validate(seed, 0, counts, curves, widths)["diag"]["revision"], 3
        )

    def test_missing_delay(self):
        state = x.u.start()
        state[:, 0] = 0
        state /= state.sum()
        p = next(x.forecast(state, [], np.array([[0.7, 0.5], [0.3, 0.5]]), 1))
        np.testing.assert_allclose(p[0], p[1])
