import unittest
from unittest.mock import patch

import rtm_carry_online_budget_confirmation_source_order_provider as provider


def combined(order, ch):
    native = provider.native
    return native.apply(native.ORDERS[order], "|".join(native.parts(ch)))


class OrderProvider(unittest.TestCase):
    def test_design_filter_on_small_product(self):
        adjacent = (0, 1, 3, 1, 0, 0)
        wrapping = (0, 5, 3, 1, 1, 1)
        distant = (1, 4, 2, 1, 1, 2)
        repeated = (2, 2, 3, 0, 1, 0), (0, 1, 0, 0, 1, 0), (0, 4, 4, 1, 0, 2)
        small = (adjacent, wrapping, distant, *repeated)
        with patch.object(provider, "product", return_value=small) as design:
            self.assertEqual(provider.worlds("test"), (adjacent, wrapping))
            self.assertEqual(provider.worlds("train"), (distant,))
            design.assert_called_with(*(range(n) for n in (6, 6, 6, 2, 2, 3)))
            with self.assertRaises(ValueError):
                provider.worlds("other")

    def test_three_modes_and_alternate_membership(self):
        small = (
            (0, 5, 3, 0, 1, 0),
            (0, 5, 3, 0, 1, 1),
            (0, 5, 3, 0, 1, 2),
            (0, 5, 3, 1, 0, 2),
        )
        with patch.object(provider, "worlds", return_value=small):
            observed = provider.Provider("test")
            outcome = provider.Provider("test", outcomes=True)
        expected = (
            ((0, 0, 5, 5, 0, 0), (0, 5), (5, 0)),
            ((0, 0, 5, 5, 0, 3), (0, 5), (5, 0)),
            ((0, 0, 5, 5, 0, 3), (3, 5), (5, 3)),
            ((0, 5, 0, 0, 5, 3), (5, 3), (3, 5)),
        )
        for i, (history, peers, targets) in enumerate(expected):
            self.assertEqual(
                observed.history(i), tuple(combined(x, "7") for x in history)
            )
            for peer, order in enumerate(peers):
                for pair, text in enumerate(combined(order, "9").split("|")):
                    self.assertEqual(observed.probe(i, peer, pair), text)
            self.assertEqual(
                outcome.targets(i), tuple(combined(x, "k") for x in targets)
            )

    def test_training_pairs_use_only_shared_changes(self):
        small = tuple((1, 4, 2, 1, 0, mode) for mode in range(3))
        x, y, z = (combined(i, "A") for i in (1, 4, 2))
        with patch.object(provider, "worlds", return_value=small) as design:
            self.assertEqual(provider.train_pairs(), ((x, y, z, y), (x, x, z, z)))
            design.assert_called_once_with("train")
            observed = provider.Provider("train")
            outcome = provider.Provider("train", outcomes=True)
        self.assertEqual(observed.history(2), (x, y, x, x, y, z))
        self.assertEqual(observed.probe(2, 1, 2), combined(2, "B").split("|")[2])
        self.assertEqual(outcome.targets(2), (combined(2, "C"), combined(4, "C")))

    def test_reject_repeated_invalid_and_out_of_phase_calls_before_execution(self):
        with patch.object(provider, "worlds", return_value=((0, 1, 2, 0, 0, 2),)):
            observed = provider.Provider("test")
            outcome = provider.Provider("test", outcomes=True)
            with self.assertRaises(TypeError):
                provider.Provider("test", outcomes=1)
        calls = (
            (observed.history, (0,)),
            (observed.probe, (0, 0, 1)),
            (outcome.targets, (0,)),
        )
        for function, args in calls:
            function(*args)
        with patch.object(provider.native, "apply", side_effect=AssertionError):
            for function, args in calls:
                with self.assertRaises(ValueError):
                    function(*args)
            with self.assertRaises(PermissionError):
                observed.targets(0)
            with self.assertRaises(PermissionError):
                outcome.history(0)
            with self.assertRaises(PermissionError):
                outcome.probe(0, 1, 1)
            for index in (-1, 1, False, 0.0):
                with self.assertRaises(ValueError):
                    observed.history(index)
            for peer, pair in ((-1, 0), (2, 0), (0, -1), (0, 3), (True, 2)):
                with self.assertRaises(ValueError):
                    observed.probe(0, peer, pair)
