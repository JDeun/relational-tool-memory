import unittest
from collections import Counter
from fractions import Fraction

import rtm_repair_memodaydory_ibis as ibis
import rtm_repair_memodaydory_quail as quail


def toy_split(extra):
    # Default gain is exactly one in 64 for V. D and K are uninformative.
    table = {
        2: [33, 31, 0, 0],
        3: [0] * 4,
        4: [33, 31, 0, 0],
        5: [27, 24 - extra, 0, 0],
        6: [6, 7 + extra, 0, 0],
        7: [0] * 4,
        8: [33, 31, 0, 0],
    }
    return {1: table, -1: table}


def one_history(extra):
    totals = {regime: {"toy": Counter()} for regime in quail.REGIMES}
    row = [2, 1, 0, 3, 0, 0, 1, 3, 0]
    quail.add_history(totals, toy_split(extra), 1, {"toy": row})
    return {regime: quail.normalize(group["toy"]) for regime, group in totals.items()}


class TestQuail(unittest.TestCase):
    def test_gain_threshold_is_strict(self):
        scores = one_history(0)
        check = scores["adaptive"]
        self.assertEqual(check["necessary"], "0")
        self.assertEqual(check["zero"], "0")
        self.assertEqual(check["fixed"], "7/64")
        self.assertEqual(check["lost"], "3/32")
        self.assertEqual(check["joint"], "17/32")
        self.assertEqual(check["net"], scores["stop"]["net"])
        self.assertEqual(check["hit"], "11/16")
        self.assertEqual(scores["stop"]["fixed"], "0")

    def test_value_of_available_and_requested_ports(self):
        scores = one_history(1)
        self.assertEqual(scores["force"], scores["D"])
        self.assertEqual(scores["adaptive"], scores["V"])
        self.assertEqual(scores["force"]["copy_d"], "1")
        self.assertEqual(scores["force"]["called_necessary"], "1")
        self.assertEqual(scores["force"]["selected_zero"], "1")
        self.assertEqual(scores["V"]["selected_necessary"], "1")
        self.assertEqual(scores["stop"]["called_necessary"], "0")
        self.assertEqual(one_history(-1)["K"]["called_zero"], "1")

    def test_link_replays_observed_u_despite_polarity(self):
        hw = ibis.Hardware((1, 2, 0, 3, 4, 5, 7, 6), (1, 1, 1, 1, -1, 1, 1, 1))
        history = (-1, -1, 1, 1, -1, 1)
        split = quail.history_law(hw, Fraction(1, 3), history)
        for table in split.values():
            self.assertGreater(min(table[2]), 0)
            self.assertEqual(table[3], table[2])
            self.assertEqual(table[4], [0] * 4)
            for b in (5, 7):
                self.assertEqual(
                    [a + c for a, c in zip(table[b], table[b + 1])], table[2]
                )

    def test_flags_condition_on_correct_denominators(self):
        counts = Counter(mass=8, joint=5, calls=0)
        for key, right, total in (
            ("T-1", 1, 2),
            ("T1", 4, 6),
            ("L0", 3, 4),
            ("L1", 2, 4),
        ):
            counts[f"joint_{key}"] = right
            counts[f"mass_{key}"] = total
        rates = quail.normalize(counts)
        self.assertEqual(rates["joint_T1"], "2/3")
        self.assertEqual(rates["joint_L0"], "3/4")
