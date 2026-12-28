import unittest

import rtm_repair_memodaydory_tarntit as t


class Adaptive(unittest.TestCase):
    def test_concealed(self):
        self.assertEqual(t.learn(lambda x: (x & 6) == 6 or bool(x & 1))[0], (1, 6))

    def test_extreme(self):
        self.assertEqual(t.learn(lambda _: False), ((), {31: False}))
        self.assertEqual(t.learn(lambda _: True)[0], (0,))
