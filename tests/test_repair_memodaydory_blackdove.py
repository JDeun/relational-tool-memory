import unittest

import rtm_repair_memodaydory_blackdove as d


class Boundary(unittest.TestCase):
    def test_equal(self):
        self.assertFalse(any(d.outcomes([4, 4, 4])))
        self.assertFalse(d.outcomes([1, 7])[-1])
        self.assertTrue(d.outcomes([2, 7])[-1])
