import unittest

import rtm_repair_memodaydory_smallheron as s


class Decisions(unittest.TestCase):
    def test_post(self):
        self.assertEqual(s.weights(2, 6, 1, 1)[0], (12, 4, 10))

    def test_mass(self):
        self.assertEqual(s.score([(1, 1, 1, 1)] * 3, 2, 4, -1)[-1], 384)
