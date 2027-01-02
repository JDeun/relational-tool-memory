import unittest

import rtm_repair_memodaydory_cedarwarbler as a


class Decay(unittest.TestCase):
    def test_inactive(self):
        _, s = a.advance((1, 2), a.K, 3, a.Q(1, 2), 0)
        self.assertEqual(s, (a.Q(1, 2), 1))

    def test_flip(self):
        i, j = a.study()
        self.assertNotEqual(i[-1], j[-1])
