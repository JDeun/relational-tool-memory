import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_macadamia as m


class MacadamiaTest(unittest.TestCase):
    def test_marginal_ties_and_joint_mode_are_separate(self):
        # The joint mode is 100. Summing over the last two bits favors r=0.
        state = m.record((), (3, 3, 3, 3, 5, 1, 1, 1))
        self.assertEqual(state.map_device, (1, 0, 0))
        self.assertEqual(state.modes, (0, 0, 0))
        uniform = m.replay(())
        self.assertEqual(uniform.map_device, (0, 0, 0))
        self.assertEqual(uniform.modes, (0, 0, 0))

    def test_reduced_masses_and_repeated_observations(self):
        positive = (1, 1, 1, 1, 1)
        negative = (1, 1, 1, 1, -1)
        original = {7: m.replay((positive, positive, negative))}
        after = m.audit(original, 7, 1)
        self.assertEqual(after.rows, (positive, negative, negative))
        # (27*5**2, 29*3**2) has common divisor 9.
        self.assertEqual(after.weights, (75, 75, 29, 29) * 2)
        self.assertEqual(original[7].rows, (positive, positive, negative))

    def test_ratio_when_old_likelihood_does_not_divide_mass(self):
        rows = ((1, 1, 1, 1, 1), (1, 1, -1, 1, -1))
        # The common divisor 3 reduces (27*17, 29*15) to (153, 145).
        self.assertEqual(m.replay(rows).weights, (153, 153, 145, 145) * 2)
        for i in range(2):
            self.assertEqual(
                m.audit({3: m.replay(rows)}, 3, i).rows[i][-1], -rows[i][-1]
            )

    def test_distinct_actions_and_answer_columns(self):
        before = m.replay(())
        policy = [list(row) for row in before.policy]
        policy[2][0] = 1 if policy[2][0] == 0 else 0
        for i, j in ((2, 1), (2, 5), (4, 2)):
            policy[i][j] ^= 1
        after = before._replace(policy=tuple(map(tuple, policy)))
        self.assertEqual(
            m.changes(before, after),
            ([], [2], [(2, "stop"), (2, "reverse_pos"), (4, "normal_neg")]),
        )

    def test_report_preserves_ids_and_counts_other_bundles(self):
        result = m.report(
            [
                {"id": 8, "rows": [[1, 1, 1, 1, -1]]},
                {"id": 2, "rows": [[1, 1, 1, 1, 1]]},
            ]
        )
        self.assertEqual(result["edits"], 2)
        self.assertEqual(result["checks"]["unrelated"], 6)
        self.assertEqual(result["changed_edits"]["bias"], 2)
        self.assertEqual(result["changed_edits"]["map"], 2)
        self.assertEqual(
            [(r["id"], r["row"]) for r in result["changed"]], [(2, 0), (8, 0)]
        )

    def test_unrelated_record_corruption_fails(self):
        original = {0: m.replay(((1, 1, 1, 1, 1),)), 1: m.replay(())}
        toggle = m.toggle

        def corrupt(table, key, index):
            toggle(table, key, index)
            table[1] = table[0]

        with patch.object(m, "toggle", corrupt), self.assertRaises(ArithmeticError):
            m.audit(original, 0, 0)
