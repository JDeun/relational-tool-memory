import unittest

import rtm_repair_memodaydory_gardenia as g


class TestGardenia(unittest.TestCase):
    def test_moments(self):
        self.assertEqual(g.weights((0.25, 0, -0.25)), (8, 16, 24, 16))
        with self.assertRaises(ValueError):
            g.weights((1, 1, -1))

    def test_sign_and_coin_order(self):
        # The lowest joint bin has R=C=-1. Deterministic sources are C and -R.
        self.assertEqual(g.event((16,) * 4, (1, -1), 0x03FA), (0, 1, 2, 2))

    def test_sensor_thresholds(self):
        entry = (1, 2, 2, 1)
        self.assertEqual(g.read([entry] * 4, (0, 1, 2, 3)), "1032")

    def test_boundary(self):
        self.assertEqual(g.event((0, 0, 0, 64), (0, 0), 0xFFFF), (3, 0, 3, 3))
        with self.assertRaises(ValueError):
            g.read([], [1])
