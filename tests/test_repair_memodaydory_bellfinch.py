import unittest

import rtm_repair_memodaydory_bellfinch as c


class Bellman(unittest.TestCase):
    def test_no_info(self):
        self.assertEqual(c.cal(c.HALF), c.HALF)
        self.assertEqual(c.run(1, 1)["loss"], c.Q(17, 64))

    def test_verify(self):
        self.assertEqual(c.update(c.HALF, c.VER, 1), (c.HALF, c.VER))
        self.assertEqual(c.run(2, 1)["loss"], c.Q(66, 128))
