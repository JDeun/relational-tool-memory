import unittest

import rtm_repair_memodaydory_brindletern as b


class Risk(unittest.TestCase):
    def test_channel(self):
        h = b.WORLD[0]
        code = b.encode(h)
        for e in b.RATES:
            self.assertEqual(sum(b.weight(k, code, e) for k in b.WORLD), 1)
            self.assertEqual(sum(b.density(h, u, e) for u in b.WORLD), 1)
            self.assertGreater(b.weight(h, code, e), 1)
            self.assertLess(b.weight(h, (*code[:3], 1 - code[3]), e), 0)
