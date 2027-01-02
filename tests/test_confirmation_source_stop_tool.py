import unittest
from collections import Counter
from contextlib import nullcontext
from functools import partial
from itertools import product
from random import Random
from unittest.mock import Mock, patch

import rtm_carry_online_budget_confirmation_source_stop_tool as m

from rtm_service.versioned_execution import ToolProtocolError


class StopTool(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(m, "NAMESPACE", "unit-tests/synthetic-stop"))
        self.native = self.enterContext(
            patch.object(
                m.source_tool,
                "_native",
                side_effect=lambda kind, strict, malformed, seq: int(strict),
            )
        )

        def http(*, provider, publication, endpoint):
            self.assertIs(publication, m.API)
            self.assertEqual(endpoint, m.ROUTE)
            return nullcontext(lambda body: provider(**body))

        def mcp(script, *, arguments, structured):
            self.assertEqual(script, m.__file__)
            self.assertTrue(structured)
            self.assertIn(arguments, ((), ("--outcomes",), ("--smoke",)))
            run = (
                m._fixed
                if arguments == ("--smoke",)
                else partial(m.provider, "mcp", outcomes=bool(arguments))
            )
            return nullcontext(lambda body: run(**body))

        self.enterContext(patch.object(m, "persistent_http_tool", http))
        self.enterContext(patch.object(m.grouped, "mcp_tool", mcp))

    def test_balanced_hidden_strata_on_independent_namespace(self):
        strata = tuple(product(range(4), ("openapi", "mcp"), (1, 4, 16, 64)))
        self.assertEqual(m.EPISODES, 20 * len(strata))
        for s, expected in enumerate(strata):
            indices = range(s, m.EPISODES, len(strata))
            self.assertTrue(all(m.design(i) == expected for i in indices))
            self.assertEqual(
                Counter(m._settings(i) for i in indices),
                Counter(product(m.RATES, [False] * 4 + [True])),
            )
        for bad in (-1, True, 0.0, m.EPISODES):
            with self.assertRaises(ToolProtocolError):
                m.design(bad)

    def test_reversed_history_and_independent_verification(self):
        with (
            patch.object(m, "_settings", return_value=(0.7, True)),
            patch.object(
                m, "_query", side_effect=AssertionError("Future query accessed")
            ),
            m.tools() as fetch,
        ):
            for i in (0, 4):
                ref = []
                for j in range(12):
                    rng = Random(f"{m.NAMESPACE}/history/{i}/{j}")
                    bit = rng.randrange(2)
                    ref += [bit ^ (rng.random() >= (0.3 if j < 8 else 0.7)), bit]
                self.assertEqual(fetch(i, "history"), ref)
                for j in (7, 0, 3):
                    rng = Random(f"{m.NAMESPACE}/verify/{i}/{j}")
                    bit = rng.randrange(2)
                    expected = [bit ^ (rng.random() >= 0.7), bit]
                    self.assertEqual(fetch(i, "verify", j), expected)
        self.assertEqual(self.native.call_count, 60)

    def test_reports_and_only_requested_noisy_bit(self):
        for i in (1, 5):
            with (
                patch.object(m, "_settings", return_value=(0.55, False)),
                m.tools() as fetch,
                m.tools(outcomes=True) as outcome,
            ):
                expected, targets = [], []
                for j in range(4):
                    rng = Random(f"{m.NAMESPACE}/query/{i}/{j}")
                    n = rng.choice((9, 11, 12))
                    price, c0, rel = [rng.randrange(2) for _ in range(3)]
                    expected += [n, price, c0]
                    targets.append(c0 ^ rel)
                    for _ in range(n):
                        hit = rng.random() < 0.55
                        a = rng.randrange(2)
                        a1 = a ^ rel ^ (not hit)
                        expected += [a, a1, 1 - a, 1 - a1]
                self.native.reset_mock()
                self.assertEqual(fetch(i, "reports"), expected)
                self.assertEqual(self.native.call_count, len(expected) - 8)
                noise = Random(f"{m.NAMESPACE}/probe/{i}/3").random() < 0.12
                self.assertEqual(fetch(i, "probe", 3), [targets[3] ^ noise])
                self.assertEqual(outcome(i, "targets"), targets)
                calls = self.native.call_args_list
                self.assertEqual(len(calls), len({c.args[3] for c in calls}))
                self.assertTrue(
                    all(c.args[0] == 0 and c.args[2] is True for c in calls)
                )

    def test_no_target_computation_or_extra_results_in_reports(self):
        class Hidden(int):
            def __xor__(self, other):
                raise AssertionError("Target computed while collecting reports")

        rng = Mock()
        rng.random.return_value = 0.25
        rng.randrange.return_value = 1
        with (
            patch.object(m, "_query", return_value=(rng, 9, 0, Hidden(0), 1)),
            m.tools() as fetch,
        ):
            self.assertEqual(len(fetch(0, "reports")), 39)
        for packet in (
            {"values": [0, 1], "target": 1},
            {"values": [True, 0]},
            {"values": [0, 1, 0]},
        ):
            with self.assertRaises(ToolProtocolError):
                m._read(packet, "verify", 1)
        for values in ([10, 0, 1], [11] + [0] * 45, [9, 2] + [0] * 37, [9] + [0] * 39):
            with self.assertRaises(ToolProtocolError):
                m._read({"values": values}, "reports", 1)

    def test_invalid_actions_and_roles_rejected_before_native(self):
        with m.tools() as fetch, m.tools(outcomes=True) as target:
            for action, idx in (
                ("targets", 0),
                ("history", 1),
                ("verify", 8),
                ("verify", -1),
                ("probe", 1),
                ("reports", True),
                ("future", 0),
            ):
                with self.assertRaises(ToolProtocolError):
                    fetch(0, action, idx)
            for action in m.ACTIONS[:-1]:
                with self.assertRaises(ToolProtocolError):
                    target(4, action)
            with self.assertRaises(ToolProtocolError):
                target(4, "targets", 1)
            valid = {"episode": 0, "action": "verify", "index": 0}
            for role, change in (
                ("mcp", {}),
                ("openapi", {"episode": "0"}),
                ("openapi", {"index": False}),
                ("openapi", {"action": "targets"}),
                ("openapi", {"extra": 1}),
            ):
                with self.assertRaises(ToolProtocolError):
                    m.provider(role, **(valid | change))
        self.native.assert_not_called()

    def test_smoke_uses_only_fixed_settings(self):
        with (
            patch.object(m, "Random", side_effect=AssertionError),
            patch("builtins.print"),
        ):
            m._smoke()
        self.assertEqual(self.native.call_count, 16)


if __name__ == "__main__":
    unittest.main()
