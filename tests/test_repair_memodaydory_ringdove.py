import unittest

import rtm_repair_memodaydory_ringdove as r


class Switch(unittest.TestCase):
    def test_double(self):
        x = r.b.prior(3, 1, 4)
        self.assertEqual(r.evolve(r.evolve(x, 2), 2), [4 * t for t in x])
        self.assertEqual(r.evolve(x, 2), [2 * t for t in r.b.prior(5, 1, 4)])
