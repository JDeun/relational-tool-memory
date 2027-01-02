import unittest

import numpy as np
import rtm_repair_memodaydory_willowbeachtern as m


class Feedback(unittest.TestCase):
    def test_values(self):
        seed = 249366001
        counts = m.a.train(seed)
        f = m.r.Filter(*m.b.estimate(counts[1]))
        for board, obs, _ in m.r.release(seed, 0, 7):
            table = m.b.project(f.law, board, obs, m.a.recover(board.history))
            x = m.features(f, table, board, obs)
            for i, raw in enumerate(m.b.totals(f.w, table)):
                self.assertAlmostEqual(x[i, 4], sum(max(v) for v in raw) / raw.sum())
                self.assertTrue(0 <= x[i, 6] <= np.log(2) + 1e-10)

    def test_fit(self):
        seed = 249366001
        counts = m.a.train(seed)
        coefs = []
        for flag in (True, False):
            coef, t = m.fit(seed, counts, flag)
            self.assertEqual(t[0], 768)
            self.assertEqual(t[1] > 0, flag)
            coefs.append(coef)
        z = m.validate(seed, 7, counts, coefs)
        self.assertEqual(z["diag"]["revision"], 3)
        self.assertEqual(z["scores"]["direct"], z["scores"]["memory"])
