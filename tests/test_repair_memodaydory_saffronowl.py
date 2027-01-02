import unittest

import numpy as np
import rtm_repair_memodaydory_saffronowl as r


class Waiting(unittest.TestCase):
    def test_no_wait(self):
        t = np.zeros((4, 9, 9, 22))
        picks = r.schedules(t)
        self.assertFalse(picks["choose"][0].any())

    def test_committed(self):
        a = r.f.fixed(5, 0, 3)
        b = r.f.fixed(5, 2, 5)
        plan = r.select(np.arange(5) > 2, a, b)
        self.assertEqual(plan.first.tolist(), [0, 0, 0, 2, 2])
        self.assertEqual(plan.branches[:, 1].tolist(), [3, 3, 3, 5, 5])
