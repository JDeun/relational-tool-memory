import unittest

import numpy as np
import rtm_repair_memodaydory_cedarplover as t


class Budget(unittest.TestCase):
    def test_all(self):
        rng = np.random.default_rng(947031)
        z = t.score([t.sample(rng, e) for e in t.TEST for _ in range(6)])
        last = z["arms"]["find"][-1]
        for arms in z["arms"].values():
            self.assertEqual(arms[-1][7], z["hard"][1])
            self.assertEqual(arms[-1][:2], last[:2])
            self.assertTrue(all(row[8] == 0 for row in arms))

    def test_resets(self):
        p = t.norm(np.ones((2, 9, 4)))
        after = t.update(p, np.array([1, 2]), np.array([False, True]))
        self.assertAlmostEqual(after[0, 1].sum(), 0)
        self.assertAlmostEqual(after[1, 2].sum(), 1)
