import unittest

import rtm_repair_memodaydory_marshbird as m


class Normal(unittest.TestCase):
    def test_endpoints(self):
        self.assertAlmostEqual(m.accuracy(2.0, 1.0, 0, 128), m.cdf(2.0), places=11)
        self.assertAlmostEqual(
            m.accuracy(2.0, 1.0, 1, 128), m.cdf(m.sqrt(5)), places=11
        )

    def test_symmetric(self):
        self.assertAlmostEqual(
            m.accuracy(2.0, 1.0, 0.25, 128), m.accuracy(2.0, 1.0, -0.25, 128), places=11
        )
