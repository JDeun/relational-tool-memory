import unittest

import rtm_repair_memodaydory_rockpipit as r


class First(unittest.TestCase):
    def test_uninformative(self):
        self.assertEqual(r.learned(r.Q(1, 2), 1, 0), (1, r.Q(1, 2)))

    def test_copy(self):
        self.assertEqual(r.learned(1, 1, 1), (r.Q(1, 2), r.Q(1, 2)))
