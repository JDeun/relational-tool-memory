"""ERBIUM hand checks on small latent or truth distributions."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_erbium as e


def table(*actions):
    return e.score_table(tuple(F(actions.count(a), len(actions)) for a in e.ANSWERS))


class TestErbium(unittest.TestCase):
    def test_switches_keep_unnormalized_mass(self):
        weights = (F(0), F(0), F(0), F(1, 8))
        self.assertEqual(e.drift(weights, e.TRUST), weights)
        self.assertEqual(e.drift(weights, e.IGNORE), (F(1, 32),) * 4)
        self.assertEqual(
            e.drift(weights, e.DEFAULT), tuple(F(k, 256) for k in (1, 3, 7, 21))
        )

    def test_device_switch_does_not_reverse_relation(self):
        self.assertEqual(
            e.drift((F(1), F(0), F(0), F(0)), (F(0), F(1))),
            (0, 1, 0, 0),
        )

    def test_tie_is_not_conflict(self):
        scores = table((1, 1, 1, 1), (-1, -1, 1, 1))
        best = e.decisions(scores)
        self.assertFalse(e.conflict(scores, best))
        self.assertEqual(best["hit"], (1, 1, 1, 1))
        self.assertEqual(best["hit"], best["joint"])

    def test_conflict_even_with_tied_joint_winners(self):
        scores = table((1, 1, 1, 1), (1, -1, -1, 1), (-1, 1, -1, 1))
        best = e.decisions(scores)
        self.assertTrue(e.conflict(scores, best))
        self.assertEqual(best["hit"], (1, 1, -1, 1))
        self.assertEqual(best["joint"], (1, 1, 1, 1))
        row = e.empty()
        e.accumulate(row, scores, F(1), best["joint"], best["hit"])
        self.assertEqual(row["corrected"], F(1, 6))
        self.assertEqual(row["lost"], F(1, 12))
        self.assertEqual(row["joint_lost"], F(1, 3))
        self.assertEqual(row["invalid"], 1)

    def test_no_change_has_no_repairs(self):
        action = (1, -1, -1, 1)
        row = e.empty()
        e.accumulate(row, table(action), F(1), action, action)
        self.assertEqual(row["joint_corrected"], 0)
        self.assertEqual(row["corrected"], 0)
        self.assertEqual(row["qhit"], [1, 1, 1, 1])
