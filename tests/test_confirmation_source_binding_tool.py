import unittest
from contextlib import nullcontext
from functools import partial
from itertools import product
from unittest.mock import call, patch

import rtm_carry_online_budget_confirmation_source_binding_tool as m
from pydantic import Field

from rtm_service.versioned_execution import ToolProtocolError

START, END = 4096, 4224


class DummyRequest(m.Request):
    episode: int = Field(ge=START, lt=END)


class BindingTool(unittest.TestCase):
    def setUp(self):
        self.assertEqual(m.EPISODES, 16 * len(m.STRATA))
        self.enterContext(patch.multiple(m, EPISODES=END, Request=DummyRequest))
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

    def test_layout_and_fixed_random_order(self):
        expected = tuple(
            product(
                range(4),
                ("openapi", "mcp"),
                (0.01, 0.35),
                (0.01, 0.35, 0.5, 0.0),
                (0.03, 0.16),
            )
        )
        self.assertEqual(tuple(map(m.design, range(START, END))), expected)
        for i in (-1, END, True, 0.0):
            with self.assertRaises(ToolProtocolError):
                m.design(i)
        with patch.object(m, "Random") as factory:
            rng = factory.return_value
            rng.randrange.side_effect = [1, 0, 1]
            rng.random.side_effect = [0.009, 0.01, 0.119]
            self.assertEqual(m._settings(START), (1, 0, 1, True, False, True))
            factory.assert_called_once_with(f"rtm/binding/5666/{START}")
            self.assertEqual(
                rng.mock_calls, [call.randrange(2)] * 3 + [call.random()] * 3
            )

    def test_native_execution_fresh_for_every_call_and_correct_action(self):
        with (
            patch.object(m, "_settings") as settings,
            m.tools() as fetch,
            m.tools(outcomes=True) as outcome,
        ):
            for j, bits in enumerate(product(range(2), repeat=6)):
                a, r, c, bad, drift, noise = bits
                settings.return_value = bits
                i = START + 2 * j
                expected = [
                    a,
                    a ^ r ^ bad,
                    1 - a,
                    1 - (a ^ r ^ bad),
                    c,
                    a ^ r,
                    r ^ drift ^ noise,
                    c ^ r ^ drift,
                ]
                for k, (action, bit) in enumerate(
                    zip(m.ACTIONS, expected, strict=True)
                ):
                    result = (outcome if action == "target" else fetch)(i, action)
                    self.assertIs(type(result), int)
                    self.assertEqual(result, bit)
                    self.native.assert_called_with(
                        m.design(i)[0], bool(bit), True, 10 * i + k
                    )
                self.assertEqual(fetch(i, "audit"), expected[5])
        self.assertEqual(self.native.call_count, 64 * 9)

    def test_observations_never_evaluate_target_expression(self):
        class Sentinel(int):
            def __xor__(self, other):
                raise AssertionError("Target evaluated before outcome stage")

        settings = (0, 1, Sentinel(1), False, False, False)
        with patch.object(m, "_settings", return_value=settings), m.tools() as fetch:
            for action in m.ACTIONS[:-1]:
                self.assertIs(type(fetch(START, action)), int)

    def test_mode_and_role_fail_closed_before_execution(self):
        with (
            patch.object(m, "_settings") as settings,
            m.tools() as fetch,
            m.tools(outcomes=True) as target,
        ):
            for args in (
                (START, "target"),
                (START, "c1"),
                (START, None),
                (True, "probe"),
                (END, "a1"),
            ):
                with self.assertRaises(ToolProtocolError):
                    fetch(*args)
            for action in m.ACTIONS[:-1]:
                with self.assertRaises(ToolProtocolError):
                    target(START, action)
            for role, request in (
                ("mcp", {"episode": START, "action": "probe"}),
                ("openapi", {"episode": START, "action": "target"}),
                ("openapi", {"episode": START, "action": "a1", "extra": 0}),
                ("openapi", {"episode": str(START), "action": "audit"}),
                ("openapi", {"episode": START, "action": "unknown"}),
            ):
                with self.assertRaises(ToolProtocolError):
                    m.provider(role, **request)
            with self.assertRaises(ToolProtocolError), m.tools(outcomes=1):
                pass
            settings.assert_not_called()
            self.native.assert_not_called()

    def test_response_contains_only_bit_and_fixture_does_not_draw_settings(self):
        with patch.object(
            m, "_settings", return_value=(0, 1, 1, False, False, False)
        ) as settings:
            self.assertEqual(
                m.provider("openapi", episode=START, action="audit"), {"rejected": 1}
            )
            settings.reset_mock()
            with patch("builtins.print"):
                m._smoke()
            settings.assert_not_called()
        for packet in (
            {"rejected": 1, "hidden": "secret"},
            {"rejected": False},
            {"rejected": 3},
            {},
            1,
        ):
            with self.assertRaises(ToolProtocolError):
                m._read(packet)


if __name__ == "__main__":
    unittest.main()
