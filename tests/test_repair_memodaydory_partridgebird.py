import unittest

import rtm_repair_memodaydory_partridgebird as p


class Paired(unittest.TestCase):
    def test_noise(self):
        self.assertEqual(p.hit(1), p.Q(53, 64))
        self.assertEqual(p.hit(0), p.Q(11, 64))

    def test_mirror(self):
        self.assertEqual(p.posterior(6, 1), p.posterior(6, 5)[::-1])
