import unittest

import rtm_repair_memodaydory_hawkowlbird as h


class Overlap(unittest.TestCase):
    def test_edit(self):
        self.assertEqual(h.edit(1), {-1: 12, 0: 12})
        self.assertEqual(h.edit(2), {0: 12, 1: 12})

    def test_folding(self):
        self.assertEqual(h.fold([4], [2, 2]), ((8,), (1,)))
        self.assertEqual(h.counts(3)["single"], [456, 408])
