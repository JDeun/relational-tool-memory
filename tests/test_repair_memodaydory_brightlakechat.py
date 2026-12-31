import unittest

import rtm_repair_memodaydory_brightlakechat as m


class Active(unittest.TestCase):
    def test_ranges(self):
        s = m.SEEDS.start
        self.assertTrue(set(m.SEEDS).isdisjoint(range(s + 30000, s + 40008)))

    def test_cross(self):
        s = 272966001
        weights, _ = m.f.develop(s + 30000, 1)
        model = m.h.train(m.d.calibrate(s + 40000, weights, 1))
        report = m.trial(s, 7, "return", True, m.j.h.fit(s), weights, model)
        sc = report["scores"]
        self.assertEqual(sc["direct"], sc["memory"])
        self.assertEqual(sc["analytic"][3], sc["fixed_reader"][3])
        self.assertEqual(sc["table_here"][3], 0)
