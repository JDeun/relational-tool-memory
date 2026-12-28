import unittest

import rtm_repair_memodaydory_newtonlark as a


class Law(unittest.TestCase):
    def test_passive(self):
        self.assertEqual(a.fixed(a.INIT, "PPPP", "cause"), 2)

    def test_pair(self):
        self.assertEqual(a.fixed(a.INIT, "P", "pair") / 6, a.Q(153, 250))
        self.assertEqual(a.end(a.INIT, "pair") / 6, a.Q(9, 20))
