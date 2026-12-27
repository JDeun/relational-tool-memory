import unittest

import rtm_repair_memodaydory_littletern as t


class Carry(unittest.TestCase):
    def test_slots(self):
        g, _, net, _ = t.r.init(41909999)
        x = t.r.rand(g, 2, 4, 8)
        self.assertEqual([t.compute(net, x, x, j)[1] for j in range(4)], [6, 5, 3, 0])
