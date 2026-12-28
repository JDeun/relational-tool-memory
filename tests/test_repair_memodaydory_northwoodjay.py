import unittest

import rtm_repair_memodaydory_northwoodjay as t


class Conflicting(unittest.TestCase):
    def test_edit(self):
        rng = t.np.random.default_rng(809036)
        for env in t.s.TEST:
            data, key = t.s.scene(rng, env)
            left = t.support(t.edit(data, 0))
            right = t.support(t.edit(data, 1))
            self.assertIn(key[-1], right)
            self.assertTrue(set(left).isdisjoint(right))
            self.assertEqual(left, t.support(t.edit(data, 2)))
