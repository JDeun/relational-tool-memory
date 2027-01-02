import unittest

import numpy as np
import rtm_repair_memodaydory_marshopaljay as x


class TestBound(unittest.TestCase):
    def test_extremes(self):
        for n in (0, 5, 6, 12, 17, 18, 21):
            for m in (0, 1):
                st = x.u.start()
                st[:] = 0
                st[0 if n < 18 else 2, 2, 1, m] = 1
                grid = x.utility.GRID
                channel = np.array([[0.75, 0.2], [0.25, 0.8]])
                for cv in (grid, 1 - grid, np.maximum(grid, 0.9 - grid)):
                    length = min(3, 23 - n)
                    for j, (_, z, d) in enumerate(
                        x.rollout(st, [0] * n, channel, length), 1
                    ):
                        _, v = x.b.predict(st, [0] * n, cv, channel, length, False)
                        bound = x.cap(z, d, j, length, cv, channel @ x.u.mode(st))
                        self.assertLessEqual(abs(sum(v[j:])), bound + 1e-12)

    def test_gate(self):
        seed = 258566001
        params = x.fit(seed)
        self.assertTrue(all(0 <= v <= 1 for v in params[3].values()))
        for k in [3, 4]:
            d = x.validate(seed, k, *params)["diag"]
            self.assertLessEqual(d["used"], d["strict"])
            self.assertEqual(d["available"], 66)
