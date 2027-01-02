import unittest

import rtm_repair_memodaydory_rosefinchblue as m


class Coupling(unittest.TestCase):
    def test_clamp(self):
        self.assertEqual(m.weights(1, "N", 0), (40, 24, 40, 24))
        self.assertEqual(m.weights(-1, "V", 1), m.weights(-1, "S", -1))

    def test_transition(self):
        self.assertEqual(m.advance((1, 0, 0, 1)), (7, 1, 1, 7))
