import unittest

import rtm_repair_memodaydory_whitethroatbird as w


class Cost(unittest.TestCase):
    def test_refuse(self):
        self.assertEqual(w.terminal(w.m.START), (0, 32, 0, 0, 0))
        self.assertEqual(w.trial(4, 0, 0)["loss"], w.Q(1, 3))

    def test_reset(self):
        self.assertLessEqual(w.trial(4, 3, 2, 2)["checks"], 2)
