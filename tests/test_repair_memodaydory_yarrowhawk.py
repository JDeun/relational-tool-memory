import unittest

import numpy as np
import rtm_repair_memodaydory_yarrowhawk as y


class Check(unittest.TestCase):
    def test_mask(self):
        w = y.h.draw(np.random.default_rng(991011), 32, 4)
        rate = np.ones((8, 3))
        p = y.a.params()
        self.assertFalse(y.policy(w, p, rate)[:, :3].any())
        alt = w._replace(task=2 - w.task, side=1 - w.side)
        np.testing.assert_array_equal(y.policy(w, p, rate), y.policy(alt, p, rate))

    def test_counts(self):
        self.assertEqual(len(y.bank(2)), 26)
        self.assertTrue(all(plan.size == 64 for plan in y.bank(2)))
