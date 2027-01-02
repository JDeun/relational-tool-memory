import unittest

import rtm_repair_memodaydory_frostbankhawk as t


class Separation(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(set(t.schedule())), 144)
        self.assertTrue(set(t.CPU).isdisjoint(t.SEEDS))

    def test_fit(self):
        m = t.c.fit(182166001)
        net = t.network(182166001, m, 0.3, 48)
        for k in range(8):
            r = t.route.trial(182166101 + k, k, m, 0.3, net, 64)
            self.assertEqual(r["info"]["drift"][:2], [0, 0])

    def test_streams(self):
        blocks = [
            0,
            1000,
            2000,
            3000,
            5000,
            9000,
            10000,
            12000,
            15000,
            17000,
            20000,
            24000,
            27000,
        ]
        self.assertEqual(
            len({z + k for z in blocks for k in range(1000)}), len(blocks) * 1000
        )
