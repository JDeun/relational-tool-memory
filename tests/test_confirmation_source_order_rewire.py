import unittest
from unittest.mock import patch

import rtm_carry_online_budget_confirmation_source_order_rewire as rewire

base = rewire.base


def combined(index, ch):
    return base.apply(base.ORDERS[index], "|".join(base.parts(ch)))


class OrderRewire(unittest.TestCase):
    def setUp(self):
        self.small = tuple((3, 15, 22, 1, 0, mode) for mode in range(3))
        self.enterContext(patch.object(base, "worlds", return_value=self.small))

    def test_flip_order_preserves_base_indices(self):
        rows = rewire.worlds()
        self.assertIsInstance(rows, tuple)
        self.assertEqual(len(rows), 12)
        for i, row in enumerate(self.small):
            self.assertEqual(
                rows[4 * i : 4 * i + 4],
                ((*row, 0, 0), (*row, 0, 1), (*row, 1, 0), (*row, 1, 1)),
            )

    def test_history_hidden_flips_and_shared_change_only(self):
        observed = rewire.Provider()
        outcome = rewire.Provider(outcomes=True)
        old = tuple(combined(j, "2") for j in (3, 15, 3, 3, 15))
        # When a link moves, its old endpoint keeps x and the old y gets z.
        cases = [((15, 3), (3, 15))] * 8 + [
            ((15, 22), (22, 15)),
            ((15, 22), (3, 22)),
            ((22, 3), (22, 15)),
            ((22, 3), (3, 22)),
        ]
        for i, (sentinels, targets) in enumerate(cases):
            self.assertEqual(
                observed.history(i), (*old, combined(3 if i < 4 else 22, "2"))
            )
            for peer, order in enumerate(sentinels):
                for k, bit in enumerate(combined(order, "5").split("|")):
                    self.assertEqual(observed.probe(i, peer, k), bit)
            self.assertEqual(
                outcome.targets(i), tuple(combined(j, "8") for j in targets)
            )

    def test_no_flip_replays_base_and_opposite_membership(self):
        with patch.object(base, "worlds", return_value=((9, 2, 14, 0, 1, 2),)):
            observed = rewire.Provider()
            outcome = rewire.Provider(outcomes=True)
            original = base.Provider()
            labels = base.Provider(outcomes=True)
        before = original.history(0)
        self.assertEqual(observed.history(0), before)
        self.assertEqual(observed.history(3), before)
        self.assertEqual(outcome.targets(0), labels.targets(0))
        self.assertEqual(outcome.targets(3), (combined(14, "8"), combined(9, "8")))
        for peer in (0, 1):
            for k in range(6):
                self.assertEqual(observed.probe(0, peer, k), original.probe(0, peer, k))
                expected = combined((9, 14)[peer], "5").split("|")[k]
                self.assertEqual(observed.probe(3, peer, k), expected)

    def test_phase_bounds_and_duplicates_before_native_execution(self):
        observed = rewire.Provider()
        outcome = rewire.Provider(outcomes=True)
        calls = (
            (observed.history, (0,)),
            (observed.probe, (0, 1, 0)),
            (outcome.targets, (0,)),
        )
        for call, args in calls:
            call(*args)
        with patch.object(base, "apply", side_effect=AssertionError):
            for call, args in calls:
                with self.assertRaises(ValueError):
                    call(*args)
            with self.assertRaises(PermissionError):
                observed.targets(0)
            with self.assertRaises(PermissionError):
                outcome.history(0)
            with self.assertRaises(PermissionError):
                outcome.probe(0, 0, 1)
            for args in ((-1, 1, 1), (12, 1, 1), (3, 2, 0), (3, 0, 6), (3, True, 0)):
                with self.assertRaises(ValueError):
                    observed.probe(*args)
            with self.assertRaises(TypeError):
                rewire.Provider(outcomes=1)
