"""Use only local dummy requests outside the registered R5617 namespace and range."""

import unittest
from contextlib import nullcontext
from functools import partial
from itertools import product
from unittest.mock import patch

import rtm_carry_online_budget_confirmation_source_tool as m
from pydantic import Field

from rtm_service.versioned_execution import ToolProtocolError

START = 4096
END = START + 32


class DummyRequest(m.Request):
    episode: int = Field(ge=START, lt=END)


class SourceTool(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.multiple(
                m,
                NAMESPACE="unit-tests/dummy-source-tool",
                EPISODES=END,
                Request=DummyRequest,
                _AUDITABLE=set(),
            )
        )

    def test_design_and_native_boundaries(self):
        self.assertEqual(
            tuple(map(m.design, range(START, END))),
            tuple(product(range(4), ("openapi", "mcp"), (0, 1), (4, 16))),
        )
        for tool, strict, malformed in product(range(4), (False, True), (False, True)):
            self.assertEqual(
                m._native(tool, strict, malformed, START), int(strict and malformed)
            )
        for i in (-1, END, True):
            with self.assertRaises(ToolProtocolError):
                m.design(i)

    def test_observation_boundary(self):
        i = START
        n = m.design(i)[-1]
        for args in (
            (-1, 2),
            (n + 1, 2),
            (0, 1),
            (0, 2, "preview", 1),
            (n, 0),
            (n, 0, "outcome"),
            (n, 0, "preview", 0),
            (n, 1, "preview", 0),
            (n, 2, "preview", -1),
            (n, 2, "inspection", 0),
            (n, 2, "outcome"),
        ):
            with self.assertRaises(ToolProtocolError):
                m.replay(i, *args)
        for args in ((n, 1), (n, 2), (0, 0), (0, 0, "outcome"), (n, 2, "outcome")):
            with self.assertRaises(ToolProtocolError):
                m.replay(i, *args, outcomes=True)
        for profile in (0, 2):
            m.replay(i, 0, profile)
        with self.assertRaises(ToolProtocolError):
            m.hidden(i)
        target = m._request(i, n, 0, "outcome", -1, True)
        with self.assertRaises(ToolProtocolError):
            m.provider("openapi", **target)

    def test_known_history_then_source_switch(self):
        i = START + 2
        _, _, d, n = m.design(i)
        self.assertEqual((d, n), (1, 4))
        with (
            patch.object(m, "NAMESPACE", "unit-tests/dummy-forced-switch"),
            patch.object(m, "Random") as factory,
        ):
            rng = factory.return_value
            rng.randrange.side_effect = [1] + [0, 1] * (n + 1)
            # Force switch and inversion. Draws at .85 miss p1 but match p2
            # iff the old high-reliability regime still holds.
            rng.random.side_effect = [0.1, 0.1] + [0.85, 0.85] * (n + 1)
            for t in range(n):
                target = m.replay(i, t, 0)["values"]
                self.assertEqual(target, {"dispatch": 0, "parser": 1})
                self.assertEqual(m.replay(i, t, 2)["values"], target)
            self.assertEqual(m.replay(i, n, 1)["values"], {"dispatch": 1, "parser": 0})
            self.assertEqual(m.replay(i, n, 2)["values"], {"dispatch": 1, "parser": 1})
            current = m.replay(i, n, 0, "outcome", outcomes=True)
            self.assertEqual(current["values"], {"dispatch": 0, "parser": 1})
            self.assertEqual(m.hidden(i), (True, True))
            factory.assert_called_once_with(f"{m.NAMESPACE}/{i}")

    def test_provider_rejects_aliases_and_invalid_signatures(self):
        i = START
        row = m.replay(i, 1, 2)
        request, packet = row["request"], row["packet"]
        with self.assertRaises(ToolProtocolError):
            m.provider("mcp", **request)
        with self.assertRaises(ToolProtocolError):
            m.provider("openapi", **(request | {"sequence": 8}))
        with self.assertRaises(ToolProtocolError):
            m._verified("openapi", request | {"sequence": 18}, packet)
        with self.assertRaises(ToolProtocolError):
            m._verified("openapi", request, packet | {"signature": "0" * 128})

    def test_signed_intervention_and_restore_with_mocked_transports(self):
        def http(*, provider, **kwargs):
            return nullcontext(lambda body: provider(**body))

        def mcp(script, *, arguments, structured):
            self.assertTrue(structured)
            self.assertIn(arguments, ((), ("--outcomes",)))
            provider = partial(m.provider, "mcp", outcomes=bool(arguments))
            return nullcontext(lambda body: provider(**body))

        self.enterContext(patch.object(m, "persistent_http_tool", http))
        self.enterContext(patch.object(m.grouped, "mcp_tool", mcp))
        observed = set()
        with m.tools() as fetch, m.tools(outcomes=True) as outcome:
            for i in range(START, END):
                _, _, d, n = m.design(i)
                p1 = fetch(i, n, 1)["values"]
                path = p1["dispatch"]
                with self.assertRaises(ToolProtocolError):
                    fetch(i, n, 2, "preview", path)
                original = fetch(i, n, 2)
                with self.assertRaises(ToolProtocolError):
                    fetch(i, n, 2, "restore")
                with self.assertRaises(ToolProtocolError):
                    m.replay(i, n, 2, "preview", 1 - path)
                preview = fetch(i, n, 2, "preview", path)
                self.assertEqual(preview, m.replay(i, n, 2, "preview", path))
                restored = fetch(i, n, 2, "restore")
                self.assertEqual(original["values"], restored["values"])
                self.assertNotEqual(
                    original["packet"]["signature"], restored["packet"]["signature"]
                )
                with self.assertRaises(ToolProtocolError):
                    m.hidden(i)
                actual = outcome(i, n, 0, "outcome")
                self.assertEqual(actual, m.replay(i, n, 0, "outcome", outcomes=True))
                inverted, switched = m.hidden(i)
                self.assertFalse(switched and not d)
                observed.add((inverted, switched))
                self.assertEqual(preview["values"]["preview-dispatch"], path)
                self.assertEqual(preview["values"]["parser"] != p1["parser"], inverted)
                p2 = original["values"]
                self.assertEqual(
                    p2["parser"] ^ inverted ^ p1["parser"], p2["dispatch"] ^ path
                )
        self.assertEqual({a for a, _ in observed}, {False, True})
        self.assertEqual({b for _, b in observed}, {False, True})
