import unittest

import rtm_repair_memodaydory_morningowl as m


class Sharing(unittest.TestCase):
    def test_sticky(self):
        v, e = m.a.CONFIG[0]
        self.assertEqual(m.pair_moment(3, 3, 3, v, e, True), v * v)
        self.assertEqual(m.pair_moment(3, 5, 4, v, e, True), v * v * e**4)
