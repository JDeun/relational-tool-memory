import unittest
from unittest.mock import Mock, patch

import rtm_repair_memodaydory_juniper as j


class JuniperTest(unittest.TestCase):
    def test_sampling_threshold(self):
        rng = Mock()
        rng.randrange.side_effect = [26, 27]
        setting = (1, 1, 1, 1)
        self.assertEqual(j.observe(rng, (0, 0, 0), setting), (*setting, 1))
        self.assertEqual(j.observe(rng, (0, 0, 0), setting), (*setting, -1))
        rng.randrange.assert_called_with(32)

    def test_negative_first_branch_selects_next_control(self):
        rng = Mock()
        rng.randrange.side_effect = [31, 0]
        first = (1, 1, 1, 1)
        second = (1, -1, -1, -1)
        tree = {
            "a": first,
            "children": [{"a": second, "children": [None, "chosen"]}, None],
        }
        controls, leaf = j.calibrate(rng, (1, 0, 1), tree)
        self.assertEqual(leaf, "chosen")
        self.assertEqual(controls, [(*first, -1), (*second, 1)])

    def test_uniform_moments_and_policy_shape(self):
        state = j.replay([], [])
        self.assertEqual(state["m"], ["1/2", "1/2", "1/4", "1/4"])
        self.assertEqual([len(row) for row in state["policy"]], [6] * 8)

    def test_correction_reuses_evidence_without_replanning(self):
        setting = (1, 1, 1, 1)
        yes, no = (*setting, 1), (*setting, -1)
        rows = [yes]
        leaf = j.replay(rows, [yes, no])
        tree = {
            "a": setting,
            "children": [None, {"a": setting, "children": [leaf, None]}],
        }
        rng = Mock()
        rng.randrange.side_effect = [0, 31]
        with patch.object(j.chestnut, "tree", return_value=tree) as plan:
            item = j.freeze(42, rows, (0, 1, 0), rng)
        plan.assert_called_once_with((55, 55, 57, 57) * 2, "soft")
        self.assertEqual(rng.randrange.call_count, 2)
        self.assertEqual(set(item), {"id", "rows", "controls", "original", "corrected"})
        self.assertEqual(item["rows"], [yes])
        self.assertEqual(item["controls"], [yes, no])
        # Soft masses by bias are 55:57 or 9:7. The two observations
        # contribute likelihood products 27*5 and 29*3 in both cases.
        self.assertEqual(item["original"]["w"], (825, 825, 551, 551) * 2)
        self.assertEqual(item["corrected"]["w"], (405, 405, 203, 203) * 2)
