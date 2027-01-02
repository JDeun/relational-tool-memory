"""Synthetic checks for the three independent ranking signals."""

import math
import unittest

from rtm_hop_direct import rank


def tool(name="", desc="", key=None, kind="string", required=True, **spec):
    fields = {key: {"type": kind, **spec}} if key else {}
    return {
        "name": name,
        "description": desc,
        "parameters": {
            "properties": fields,
            "required": [key] if key and required else [],
        },
    }


class DirectRanking(unittest.TestCase):
    def test_empty_and_tied_options(self):
        self.assertEqual(
            rank("", tool(), "", []), {"name": [], "lexical": [], "schema": []}
        )
        self.assertEqual(
            rank("", tool(), "", [tool(), tool()]),
            {k: [0.0, 0.0] for k in ("name", "lexical", "schema")},
        )

    def test_name_channel_ignores_everything_else(self):
        options = [tool("vessel_log"), tool("", "Vessel log", key="log")]
        self.assertEqual(
            rank("VESSEL log", tool("port"), "abc", options)["name"], [1.0, 0.0]
        )
        self.assertEqual(rank("vessel log", tool(), "", options)["name"], [1.0, 0.0])
        self.assertEqual(rank("vessel log", tool(), "", options)["lexical"][0], 0.0)

    def test_bm25_query_field_weights(self):
        opts = [tool(desc="map"), tool(desc="quay")]
        scores = rank("map map", tool(desc="map"), "QUAY", opts)
        self.assertAlmostEqual(scores["lexical"][0], 1.55 * math.log(2))
        self.assertAlmostEqual(scores["lexical"][1], 0.75 * math.log(2))

    def test_type_and_missing_observation(self):
        opts = [tool(key="x", kind=t) for t in ("integer", "string", "number")]
        self.assertEqual(rank("", tool(), "  ", opts)["schema"], [0.0, 0.0, 0.0])
        self.assertEqual(rank("", tool(), "47", opts)["schema"][0], 0.18)
        values = rank("", tool(), "-2.5", opts)["schema"]
        self.assertGreater(values[2], values[1])
        self.assertGreater(values[1], values[0])
        self.assertGreater(rank("", tool(), "abc", opts)["schema"][1], 0.0)
        dated = [tool(key="x", format="date"), tool(key="x")]
        for date in ("2026-02-01", "1 FEB 2026", "February 1, 2026"):
            a, b = rank("", tool(), date, dated)["schema"]
            self.assertGreater(a, b)

    def test_input_semantics_and_required(self):
        producer = tool("get_harbor", "Returns harbor. Accepts vessel name.")
        opts = [
            tool(key="harbor"),
            tool(key="harbor", required=False),
            tool(key="rail"),
        ]
        scores = rank("", producer, "", opts)["schema"]
        self.assertGreater(scores[0], scores[1])
        self.assertGreater(scores[1], scores[2])
        arrays = [
            tool(key="x", kind="array", items={"type": "integer"}),
            tool(key="x", kind=["null", "integer"]),
        ]
        a, b = rank("", tool(), "47", arrays)["schema"]
        self.assertGreater(b, a)
        self.assertGreater(a, 0.0)

    def test_order_and_case(self):
        q = "Lookup dock"
        p = tool("get_port", "Returns port name")
        opts = [
            tool("lookup_dock", "dock locator", "port"),
            tool("lookup_bus", "city schedule", "city"),
        ]
        lower = rank(q, p, "East", opts)
        upper = rank(
            q.upper(),
            tool("GET_PORT", "RETURNS PORT NAME"),
            "EAST",
            [
                tool("LOOKUP_BUS", "CITY SCHEDULE", "CITY"),
                tool("LOOKUP_DOCK", "DOCK LOCATOR", "PORT"),
            ],
        )
        for channel in ("name", "lexical", "schema"):
            self.assertEqual(lower[channel], upper[channel][::-1])
