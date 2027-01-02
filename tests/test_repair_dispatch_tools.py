"""Behavioral checks for twelve fixed in-memory standard library probes."""

import calendar
import decimal
import json
import unittest
import zipfile
from unittest.mock import patch

import numpy as np
import rtm_repair_dispatch_tools as tools


class DispatchTools(unittest.TestCase):
    def test_distinct_inputs_and_disabled_first_serialization(self):
        x, y = tools.library()
        self.assertEqual(x.shape, (12, 3))
        self.assertEqual(y.shape, (12, 3, 2))
        self.assertEqual(len(set(x.flat)), 36)
        self.assertEqual(len(set(tools.NAMES)), 12)
        self.assertEqual(len(tools.DESCRIPTIONS), 12)
        for i, name in enumerate(tools.NAMES):
            self.assertTrue(tools.DESCRIPTIONS[i].startswith(name + " "))
            self.assertEqual(len(set(y[i].flat)), 6)
        for tool, stage, flag in np.ndindex(y.shape):
            self.assertEqual(
                tools.call(tool, flag, stage), (x[tool, stage], y[tool, stage, flag])
            )

    def test_enabled_setting_matches_each_requested_api(self):
        _, response = tools.library()
        expected = [
            ('{"z": 5, "a": 1}', '{"a": 1, "z": 5}'),
            ("red,tea\r\n", '"red","tea"\r\n'),
            ("sunflower", "sunfl\nower"),
            ('"pear" &amp; apple', "&quot;pear&quot; &amp; apple"),
            ("Blue boat", "gold boat"),
            ("id=%5B1%2C+2%5D", "id=1&id=2"),
            ("{'weight': 4, 'height': 3}", "{'height': 3, 'weight': 4}"),
            ('{"HostName": "oak"}', '{"hostname": "oak"}'),
        ]
        np.testing.assert_array_equal(response[:8, 0], expected)
        self.assertNotIn("north", response[8, 0, 0])
        self.assertIn(" north\n-oak\n+OAK\n south\n", response[8, 0, 1])
        self.assertEqual(json.loads(response[9, 0, 0])[0], [0, 1, 2, 3, 4, 5, 6])
        self.assertEqual(json.loads(response[9, 0, 1])[0], [1, 2, 3, 4, 5, 6, 7])
        np.testing.assert_array_equal(
            response[10], [["1.2", "1.3"], ["-2.3", "-2.4"], ["4.7", "4.8"]]
        )
        for pair in response[11]:
            off, on = map(json.loads, pair)
            self.assertEqual(off["method"], zipfile.ZIP_STORED)
            self.assertEqual(on["method"], zipfile.ZIP_DEFLATED)
            self.assertEqual(off["crc"], on["crc"])

    def test_deterministic_without_files_network_or_global_settings(self):
        baseline = tools.library()
        weekday = calendar.firstweekday()
        denied = AssertionError("Unexpected external access")
        with (
            patch("builtins.open", side_effect=denied),
            patch("io.open", side_effect=denied),
            patch("socket.socket", side_effect=denied),
            decimal.localcontext() as ctx,
        ):
            ctx.prec = 1
            ctx.traps[decimal.Inexact] = True
            ctx.clear_flags()
            check = tools.library()
            self.assertFalse(any(ctx.flags.values()))
        self.assertEqual(weekday, calendar.firstweekday())
        for original, observed in zip(baseline, check, strict=True):
            np.testing.assert_array_equal(original, observed)

    def test_reject_invalid_indices_and_uninformative_results(self):
        for args in (
            (-1, 1, 0),
            (12, 0, 0),
            (2, -1, 1),
            (3, 2, 0),
            (11, 0, -1),
            (1, 1, 3),
            (1.0, 0, 0),
        ):
            with self.assertRaises(ValueError):
                tools.call(*args)
        with (
            patch.object(tools, "call", return_value=("same", "same")),
            self.assertRaises(ValueError),
        ):
            tools.library()
