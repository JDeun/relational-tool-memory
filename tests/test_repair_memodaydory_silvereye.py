"""Hand checks on individual SILVEREYE paths and observation pairs."""

import unittest

import rtm_repair_memodaydory_silvereye as s


class SilvereyeTests(unittest.TestCase):
    def test_setting_alias(self):
        a, b = s.SETTINGS
        self.assertEqual(s.counts(a, 1)[1], (41, 47, 35, 47))
        self.assertEqual(s.counts(b, 1)[1], (35, 41, 35, 29))
        self.assertEqual(s.counts(a, 2)[1][0], 2 * 41 * 23)

    def test_one_count_pair(self):
        first = next(s.training(1, "both"))
        self.assertEqual(first, (23 * 29, 17 * 23, 29 * 29, 17 * 35))

    def test_exact_purchase_boundary(self):
        self.assertEqual(s.decision(17, 24, 3, -3), (False, -1, -1))
        self.assertEqual(s.decision(0, 1, 3, -3), (True, 1, -1))

    def test_no_possible_source_doubt(self):
        # Always follow the second command. Its average reliability is 1/2.
        base, slope, paid = s.coefficients(1, 1)
        self.assertEqual(paid, 0)
        self.assertEqual(base + 8 * slope, len(s.OBS) * 256)
        self.assertEqual(base - 8 * slope, 0)
