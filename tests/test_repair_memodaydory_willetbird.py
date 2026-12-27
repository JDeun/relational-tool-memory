import unittest

import rtm_repair_memodaydory_willetbird as w


class Quotient(unittest.TestCase):
    def test_back(self):
        a = (2, 1, 0, 2)
        self.assertEqual(w.invert(w.state(a)), a)
        self.assertEqual(w.invert(w.child(w.state(a), 3)), (2, 1, 0, 3))
