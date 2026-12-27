import unittest

import rtm_repair_memodaydory_firecrown as f


class Scale(unittest.TestCase):
    def test_ratios(self):
        self.assertEqual(f.ratios([f.Q(1), f.Q(2)], [3, 6]), [3, 3])
        self.assertEqual(sum(f.mass((0, 0, 0), f.Q(1, 2), f.Q(1), True)), 1)
