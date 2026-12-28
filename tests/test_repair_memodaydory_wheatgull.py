import unittest

import rtm_repair_memodaydory_wheatgull as t


class Conflicting(unittest.TestCase):
    def test_edit(self):
        rng = t.np.random.default_rng(829103)
        for env in t.s.TEST:
            data, key = t.s.scene(rng, env)
            left = t.support(t.edit(data, 0))
            right = t.support(t.edit(data, 1))
            self.assertIn(key[-1], right)
            self.assertTrue(set(left).isdisjoint(right))
            self.assertEqual(left, t.support(t.edit(data, 2)))

    def test_run(self):
        t.torch.set_num_threads(1)
        rng = t.np.random.default_rng(829104)
        system, _ = t.m.fit(829105, rng, 8, 1)
        z = t.compare(system, [t.s.scene(rng, e) for e in t.s.TEST])
        self.assertEqual(z["restored"], 4)
