import unittest

import rtm_repair_memodaydory_mistygull as t


class Abstain(unittest.TestCase):
    def test_policy(self):
        w = (1,) * 9
        self.assertEqual(t.best(w, 0, (0, 1))[0], t.Q(9, 4))
        self.assertEqual(t.best(w, 3, (0, 1))[0], t.Q(6, 4))
        self.assertEqual(t.best(w, 8, (0, 1))[0], 0)
