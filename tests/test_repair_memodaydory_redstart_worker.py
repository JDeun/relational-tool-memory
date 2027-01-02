import unittest

import rtm_repair_memodaydory_redstart_worker as w


class Proof(unittest.TestCase):
    def test_counts(self):
        raw = {
            "lengths": [3] * 4,
            **{"cost_" + arm: [[[1, 0], [1, 8]] for _ in range(4)] for arm in w.TRACK},
        }
        work = w.observed_work({}, {"signal": [[[0, 0, 0, 0], [1, 1, 0, 0]]]}, raw)
        for arm in w.TRACK:
            self.assertEqual(work[arm]["counts"]["small"], 4)
            self.assertEqual(work[arm]["rows"]["raw4"], 12)
            self.assertFalse(w.work_flags(work)[arm + "_any_word"])

    def test_flags(self):
        row = w.blank()
        row["held"]["n"] = 3
        row["held"]["fixed"] = [2, 0]
        row["switched"]["fixed"] = [0, 1]
        self.assertFalse(w.edit_flags(row, "full")["full_fixed_positive"])
        self.assertTrue(w.edit_flags(row, "full")["full_only_equal"])
        row["switched"]["n"] = 0
        with self.assertRaises(ValueError):
            w.edit_flags(row, "full")
