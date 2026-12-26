import unittest
from fractions import Fraction as Q
from unittest.mock import patch

import rtm_repair_memodaydory_moose as m


class MooseTest(unittest.TestCase):
    def test_signal_direction(self):
        self.assertEqual(m.posterior(1, 0, (0, 1, 2, 3)), [7, 1, 3, 5])
        self.assertEqual(m.posterior(1, 1, (0, 1, 2, 3)), [5, 7, 1, 3])

    def test_repeated_label(self):
        self.assertEqual(m.posterior(0, 2, (1, 2, 2, 1)), [0, 2, 14, 0])
        self.assertEqual(m.posterior(2, 3, (2, 2, 2, 2)), [0, 0, 16, 0])

    def test_separate_optima(self):
        self.assertEqual(m.optimal([4, 4, 4, 4]), (0, 0))
        self.assertEqual(m.optimal([5, 4, 1, 6]), (1, 3))
        self.assertEqual(m.optimal([7, 0, 7, 2]), (2, 0))

    def test_swap(self):
        self.assertEqual(m.differences(1, 2, 0), ((1, 0, 0), (0, 1, 0)))
        self.assertEqual(m.differences(1, 2, 1), ((1, 1, 1), (0, 0, 0)))
        self.assertEqual(m.differences(3, 3, 3), ((0, 0, 0), (0, 0, 0)))

    def test_rates(self):
        row = m.rates((10, 6, 4), 16)
        self.assertEqual(row["joint"], Q(1, 4))
        self.assertEqual(row["bit"], Q(1, 2))
        self.assertEqual(row["first"], Q(5, 8))

    def test_reject_bad_input(self):
        for seq in ("0", "4" * m.ROWS):
            with self.assertRaises(ValueError):
                m.policies({"center": seq}, ())

    def test_drops(self):
        rows = [[16, 0, 0, 0]] * 12
        left = [0] + [3] * 11
        right = [3] * 12
        with patch.object(m, "PAYLOADS", ((0, 0, 0, 0),)), patch.object(m, "DENOM", 16):
            out = m.paired(left, right, rows)
        for obj in ("bit", "joint"):
            self.assertEqual(out[obj]["mean"], Q(1, 12))
            self.assertEqual(out[obj]["by_family"][0]["fixes"], Q(1, 4))
            self.assertEqual(out[obj]["min_drop_report"], 0)
            self.assertEqual(out[obj]["drop_report"][1]["mean"], Q(1, 9))
            self.assertEqual(out[obj]["drop_cell"][1]["mean"], Q(1, 11))
            self.assertEqual(out[obj]["drop_cell"][0]["mean"], 0)
