import unittest

import rtm_repair_memodaydory_ferret as f


class SuffixAccounting(unittest.TestCase):
    def test_fixed_includes_failed_trials(self):
        rows = f.summarize([16, 16, 1, 8], [0, 4, 2, 16])
        fixed = rows["methods"]["2"]
        self.assertEqual(fixed["success"], 1)
        self.assertEqual(fixed["prefix"], 8)
        self.assertEqual(fixed["prefix_failed"], 6)
        self.assertEqual(fixed["remaining_failed"], 42)
        self.assertEqual(fixed["generated"], 50)
        self.assertEqual(fixed["radius_pass_but_branch"], 1)
        self.assertEqual(fixed["steps_with_prefill"], 66)
        self.assertEqual(rows["oracle"]["generated"], 15 + 8)
        self.assertEqual(rows["full"]["generated"], 64)

    def test_adaptive_includes_early_branch(self):
        rows = f.summarize([16, 16, 1, 8], [0, 4, 2, 16])
        adaptive = rows["methods"]["adaptive"]
        self.assertEqual(adaptive["success"], 2)
        self.assertEqual(adaptive["generated"], 0 + 4 + 16 + 16)
        self.assertEqual(adaptive["prefix"], 6)
        self.assertEqual(adaptive["radius_checks"], 1 + 4 + 3 + 5)
        self.assertEqual(adaptive["map_applications"], 2)
        self.assertEqual(adaptive["apply_add"], 144)

    def test_reject_unsafe_boundary(self):
        # Prefix 4 checks positions 0..3. A difference at 4 must not pass.
        with self.assertRaises(ArithmeticError):
            f.decisions(4, 4, "4")
        self.assertEqual(f.decisions(3, 4, "4")["branch_before_b"], 1)

    def test_unreachable(self):
        row = f.decisions(16, 16, "adaptive")
        self.assertEqual(row["prefix"], 0)
        self.assertEqual(row["generated"], 16)
        self.assertEqual(row["unchanged_failed"], 1)

    def test_retain_once(self):
        row = f.preparation(2)
        self.assertEqual(row["edited_rows"], 4)
        self.assertEqual(row["closed_form_radii"], 32)
        self.assertEqual(row["retained_fixed"], 122)
        self.assertEqual(row["retained_adaptive"], 130)
