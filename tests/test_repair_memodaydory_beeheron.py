import unittest

import rtm_repair_memodaydory_beeheron as b


class Review(unittest.TestCase):
    def test_flip(self):
        p = ((0, 1), (1, 1))
        self.assertEqual(b.flip(p), ((0, 0), (1, 1)))
        self.assertEqual(b.flip(b.flip(p)), p)
        self.assertNotEqual(b.state(p)[0], b.state(b.flip(p))[0])
