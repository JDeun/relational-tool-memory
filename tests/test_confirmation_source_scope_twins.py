import unittest
from unittest.mock import patch

import rtm_carry_online_budget_confirmation_source_scope_twins as twins


def descriptor(k, a, b, malformed):
    return (*(int(j == k) for j in range(4)), a, b, malformed)


def simulated(row, strict, marker, *, target):
    return int(strict)


class ScopeTwins(unittest.TestCase):
    def setUp(self):
        rows = tuple((21, 3, 1, c, e) for c in range(4) for e in range(2))
        rows += ((42, 1, 0, 3, 1),)
        self.enterContext(patch.object(twins, "EPISODES", len(rows)))
        self.enterContext(patch.object(twins, "_schedule", return_value=rows))
        self.enterContext(
            patch.object(twins.scope, "_schedule", side_effect=AssertionError)
        )
        native = twins.scope.native
        self.enterContext(patch.object(native, "descriptor", side_effect=descriptor))
        self.parser = self.enterContext(
            patch.object(native, "native_result", side_effect=simulated)
        )

    def test_only_target_changes_between_twins(self):
        source, outcome = twins.Provider(), twins.Provider(outcomes=True)
        for i in range(8):
            cause, exception = divmod(i, 2)
            global_change = int(cause == 3)
            self.assertEqual(twins.layout(i), (3, 1))
            self.assertEqual(source.history(i), (0, 1, 0, 1, 0, 1, 0, 1, 0))
            self.assertEqual(source.alert(i), 1)
            self.assertEqual(source.probe(i, 2), global_change)
            changed = global_change ^ exception
            self.assertEqual(source.probe(i, 3), 1 ^ changed)
            with self.assertRaises(PermissionError):
                outcome.reveal(i)
            self.assertEqual(outcome.targets(i), (1 ^ changed, changed))
            self.assertEqual(outcome.reveal(i), (cause, exception))
            with self.assertRaises(PermissionError):
                source.reveal(i)
        self.assertEqual(self.parser.call_count, 8 * 14)
        self.assertEqual(
            sum(c.kwargs["target"] for c in self.parser.call_args_list), 16
        )

    def test_t_probe_uses_source_implementation_once(self):
        source, outcome = twins.Provider(), twins.Provider(True)
        self.assertEqual(twins.layout(8), (1, 0))
        self.parser.side_effect = [1, 0, 1, 0]
        self.assertEqual(source.probe(8, 3), 1)
        self.assertEqual(source.probe(8, 2), 0)
        self.assertEqual(outcome.targets(8), (1, 0))
        t, c, target, other = self.parser.call_args_list
        self.assertEqual(t.args[0], descriptor(0, 1, 0, 1))
        self.assertEqual(c.args[0], descriptor(3, 1, 0, 1))
        self.assertEqual(target.args[:2], t.args[:2])
        self.assertEqual(other.args[0], descriptor(0, 1, 1, 1))
        self.assertEqual(
            [call.kwargs["target"] for call in (t, c, target, other)],
            [False, False, True, True],
        )

    def test_failed_second_target_never_reveals(self):
        outcome = twins.Provider(True)
        self.parser.side_effect = [0, RuntimeError("synthetic target failure")]
        with self.assertRaises(RuntimeError):
            outcome.targets(0)
        with self.assertRaises(PermissionError):
            outcome.reveal(0)

    def test_phase_indices_and_duplicate_guards(self):
        source, outcome = twins.Provider(), twins.Provider(True)
        for i in (-1, 9, True, 1.0):
            with self.assertRaises(ValueError):
                twins.layout(i)
            with self.assertRaises(ValueError):
                source.probe(i, 2)
        for index in (-1, 0, 1, 4, True, 2.0):
            with self.assertRaises(ValueError):
                source.probe(0, index)
        for call in (outcome.history, outcome.alert, source.targets, source.reveal):
            with self.assertRaises(PermissionError):
                call(0)
        with self.assertRaises(PermissionError):
            outcome.probe(0, 3)
        self.parser.assert_not_called()
        for call, args in (
            (source.history, (0,)),
            (source.alert, (0,)),
            (source.probe, (0, 2)),
            (source.probe, (0, 3)),
            (outcome.targets, (0,)),
        ):
            call(*args)
            with self.assertRaises(ValueError):
                call(*args)
        self.assertEqual(self.parser.call_count, 14)
        with self.assertRaises(PermissionError):
            outcome.reveal(1)
