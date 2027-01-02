import unittest

import rtm_repair_memodaydory_frostfinch as h


class Update(unittest.TestCase):
    def test_gauge(self):
        p = h.f.norm([h.Q(4), h.Q(2), h.Q(7)])
        for i in range(3):
            e = (i, p, 1)
            s = (h.Q(1),) * 4
            self.assertEqual(h.full([e]), h.decode(h.step(s, e)))
            self.assertEqual(h.step(h.step(s, e), e, -1), s)
