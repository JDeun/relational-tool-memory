import unittest

import numpy as np
import rtm_repair_memodaydory_silverharrierjay as c


class TestTask(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = c.q.fit(158856001)
        cls.cal = c.calibrate(158856001)

    def test_identity(self):
        # Same observation, incompatible best answers.
        x = c.q.Target(np.zeros(1, int), np.zeros(1, int), np.ones(1, int), False)
        p = c.tool(x, np.array([-1.0]))
        self.assertEqual(p.argmax(), 1)
        self.assertLess((0.5 * p + 0.5 * c.s.O[0]).max(), 0.5 + 0.5 * p.max())

    def test_plan(self):
        for k in c.CASES:
            row = c.trial(158856100 + k, k, self.model, self.cal, 64)
            if k == 0:
                self.assertEqual(row["scores"]["ignored"], row["scores"]["memory"])

    def test_missing(self):
        t = c.Job(158856210, 64, 2)
        w = c.prior(self.cal, t.flag)
        np.testing.assert_array_equal(w, np.tile(w[:1], (128, 1)))

    def test_post(self):
        t = c.Job(158856301, 64, 0)
        w = c.prior(self.cal, t.flag, True)
        np.testing.assert_array_equal(w, c.update(self.cal, w, t.coin, t.ask(t.coin)))
