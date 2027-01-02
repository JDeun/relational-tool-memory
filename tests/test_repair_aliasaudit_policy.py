import unittest

import numpy as np
import rtm_repair_aliasaudit_policy as p


class AuditPolicy(unittest.TestCase):
    def test_signals(self):
        post, err = p.beliefs()
        self.assertEqual(post[0, 0], 0.5)
        self.assertGreater(post[1, 1], 0.5)
        self.assertLess(post[1, 0], 0.5)
        self.assertGreater(err[3, 0], p.FEE)
        self.assertLess(err[4, 0], p.FEE)
        self.assertTrue((np.triu(err, 1) == 0).all())

    def test_terminal_and_lookahead(self):
        _, err = p.beliefs()
        v, buy, greedy = p.plan(err)
        np.testing.assert_array_equal(buy[-1], greedy[-1])
        self.assertTrue((buy >= greedy).all())
        self.assertTrue((buy != greedy).any())
        self.assertFalse(v[-1].any())
        self.assertLessEqual(v[0, 0, 0], p.N * p.FEE)
        for invalid in [err[:-1], err - 1, err * np.nan]:
            with self.assertRaises(ValueError):
                p.plan(invalid)

    def test_switch(self):
        e = p.environments()
        np.testing.assert_array_equal(e[-2:, :32], e[:2, :32])
        np.testing.assert_array_equal(e[-2:, 32:], e[1::-1, 32:])
