import unittest

import rtm_repair_memodaydory_alabasterjay as a


class Transport(unittest.TestCase):
    def test_destroy(self):
        self.assertEqual(a.move(a.K, a.K, 1, 1), (0, 0))

    def test_projection(self):
        e = a.move(a.K, a.L, a.Q(1, 2), a.Q(1, 2))
        self.assertEqual(e, (a.Q(41, 100), -a.Q(3, 25)))
