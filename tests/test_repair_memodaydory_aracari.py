import unittest

import rtm_repair_memodaydory_aracari as a


class Plane(unittest.TestCase):
    def test_common(self):
        self.assertEqual(a.primitive((0, -3, 9)), (0, 1, -3))
        self.assertEqual(a.primitive((0, 0)), ())

    def test_regions(self):
        plane = ((1, 0, 0), (0, 1, 0), (1, 1, 0))
        self.assertEqual(a.rank(plane), 2)
        self.assertEqual(a.regions(plane), 6)
        self.assertEqual(a.regions(plane + ((0, 0, 1),)), 12)
        self.assertEqual(a.regions(((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1))), 14)
