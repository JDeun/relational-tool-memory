"""Small integer-likelihood and orientation examples."""

import unittest

import rtm_repair_memodaydory_babbler as b


class BabblerTests(unittest.TestCase):
    def test_inactive_and_active(self):
        self.assertEqual(b.likelihood((1, -1, -1), (0, 1, -1), (6, 2, 3)), 8 * 6 * 11)

    def test_reversed_state(self):
        key = (1, -1, 1, 1, 1, -1)
        row = next(row for row in b.states() if row[2] == key)
        self.assertEqual(row, (3, -1, key, (0, 0, 1, -1)))

    def test_report_permutation(self):
        means = (1, 1, 1)
        slopes = (4, 4, 4)
        self.assertEqual(b.likelihood((-1, 1, 1), means, slopes), 4 * 12 * 12)
        self.assertEqual(b.likelihood((1, -1, 1), means, slopes), 4 * 12 * 12)
