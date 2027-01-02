import unittest
from unittest.mock import patch

import rtm_carry_online_budget_confirmation_source_scope_tools as tools


def descriptor(k, a, b, malformed):
    return (*tuple(int(j == k) for j in range(4)), a, b, malformed)


def simulated(row, strict, marker, *, target):
    return int(strict)


class ScopeTools(unittest.TestCase):
    def setUp(self):
        # Synthetic schedule only, with defaults 1,0,1,0 and effects 1,0.
        cases = tuple((21, 3, 1, m) for m in range(4)) + ((42, 0, 1, 3),)
        self.enterContext(patch.object(tools, "_schedule", return_value=cases))
        self.enterContext(patch.object(tools, "EPISODES", len(cases)))
        self.enterContext(
            patch.object(tools.native, "descriptor", side_effect=descriptor)
        )
        self.parser = self.enterContext(
            patch.object(tools.native, "native_result", side_effect=simulated)
        )

    def test_public_layout_and_descriptors(self):
        self.assertEqual(tools.layout(0), (3, 1))
        self.assertEqual(tools.layout(4), (0, 1))
        for s, axis in ((3, 1), (2, 0)):
            h, p, t = tools.descriptors(s, axis)
            self.assertEqual((len(h), len(p), len(t)), (9, 3, 2))
            roles = [(s + j) % 4 for j in range(4)]
            self.assertEqual([row.index(1) for row in h], roles + roles[:3] + roles[:2])
            self.assertEqual(p, h[4:7])
            self.assertEqual([row.index(1) for row in t], [roles[-1]] * 2)
            self.assertTrue(all(row[4:] == (0, 0, 1) for row in h[:4]))
            self.assertTrue(all(row[4:] == (1 - axis, axis, 1) for row in (*p, t[0])))
            self.assertTrue(all(row[4:] == (axis, 1 - axis, 1) for row in h[7:]))
            self.assertEqual(t[1][4:], (1, 1, 1))
        self.parser.assert_not_called()

    def test_observations_are_native_and_initial_alert_is_identical(self):
        source = tools.Provider()
        for i in range(4):
            self.assertEqual(source.history(i), (0, 1, 0, 1, 0, 1, 0, 1, 0))
            self.assertEqual(source.alert(i), 1)
        # Defaults 0,1,0,1, effects 0,1 with the changing axis enabled.
        self.assertEqual(source.history(4), (0, 1, 0, 1, 1, 0, 1, 0, 1))
        self.assertEqual(source.alert(4), 0)
        self.assertEqual(self.parser.call_count, 50)
        for call in self.parser.call_args_list:
            self.assertFalse(call.kwargs["target"])
            self.assertEqual(call.args[0][-1], 1)
            self.assertIs(type(call.args[1]), bool)
        self.parser.side_effect = lambda row, strict, marker, *, target: int(not strict)
        self.assertEqual(source.probe(0, 0), 1)

    def test_all_scopes_with_separate_two_probe_plans(self):
        ab, c = tools.Provider(), tools.Provider()
        outcome = tools.Provider(outcomes=True)
        expected = (
            ((0, 1, 0), (1, 0)),
            ((1, 1, 0), (1, 0)),
            ((1, 0, 0), (1, 0)),
            ((1, 0, 1), (0, 1)),
        )
        for i, (probes, targets) in enumerate(expected):
            result = (ab.probe(i, 0), ab.probe(i, 1), c.probe(i, 2))
            self.assertEqual(result, probes)
            with self.assertRaises(PermissionError):
                outcome.reveal(i)
            self.assertEqual(outcome.targets(i), targets)
            self.assertEqual(outcome.reveal(i), i)
            with self.assertRaises(PermissionError):
                ab.reveal(i)
        self.assertEqual(self.parser.call_count, 20)
        self.assertEqual(sum(c.kwargs["target"] for c in self.parser.call_args_list), 8)

    def test_failed_target_cannot_reveal(self):
        outcome = tools.Provider(True)
        self.parser.side_effect = [0, RuntimeError("synthetic")]
        with self.assertRaises(RuntimeError):
            outcome.targets(0)
        with self.assertRaises(PermissionError):
            outcome.reveal(0)

    def test_guards_reject_requests_before_execution(self):
        source, outcome = tools.Provider(), tools.Provider(True)
        for bad in (-1, 5, 0.0, True):
            with self.assertRaises(ValueError):
                tools.layout(bad)
        for s, axis in ((4, 0), (1, 2), (False, 1)):
            with self.assertRaises(ValueError):
                tools.descriptors(s, axis)
        for idx in (-1, 3, True):
            with self.assertRaises(ValueError):
                source.probe(1, idx)
        for call in (source.targets, outcome.alert, outcome.history, outcome.reveal):
            with self.assertRaises(PermissionError):
                call(0)
        with self.assertRaises(PermissionError):
            outcome.probe(0, 0)
        self.parser.assert_not_called()
        source.probe(0, 2)
        with self.assertRaises(ValueError):
            source.probe(0, 2)
        source.probe(0, 0)
        with self.assertRaises(ValueError):
            source.probe(0, 1)
        self.assertEqual(self.parser.call_count, 2)
        for call in (source.history, source.alert, outcome.targets):
            call(1)
            with self.assertRaises(ValueError):
                call(1)
        self.assertEqual(self.parser.call_count, 14)
