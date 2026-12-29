import unittest

import rtm_repair_memodaydory_cedarbankgull as t


class Check(unittest.TestCase):
    def test_gate(self):
        trained = t.a.c.fit(179356001)
        table = t.m.compile_table(trained[1][2])
        for k in range(8):
            row = t.trial(179356101 + k, k, trained, table, 128)
            miss, change = row["info"]["skipped"]
            self.assertGreaterEqual(miss, change)

    def test_no_gain(self):
        x = t.np.zeros((3, 10))
        v = t.np.ones(10)
        tab = [0.1, 0.1, 0.1, 0.1, 0.15]
        self.assertTrue(
            t.np.allclose(t.m.score((0, x, x), v, tab), t.m.value(0.55, 0.45, v, tab))
        )
