import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_outcomes as m


class Targets(unittest.TestCase):
    def test_audit(self):
        rows = np.array(
            [
                [0, 4, 3, 1, 1, 1, 0, 0],
                [1, 16, 8, 0, 1, 0, 1, 1],
                [1, 4, 2, 1, 0, 1, 1, 1],
            ]
        )
        y, info = m.audit(rows, [1, 1, 0], [(0, 0), (1, 1), (0, 1)])
        np.testing.assert_array_equal(y, [1, 0, 0])
        self.assertEqual(info["activeCorrect"], 2)
        self.assertEqual(info["both"], 1)
        self.assertEqual(info["switches"], 2)
        with self.assertRaises(ValueError):
            m.audit(rows, [1, 1], [(0, 0)] * 3)

    def test_bad_seal(self):
        with (
            patch.object(m.evidence, "sha", return_value="wrong"),
            patch.object(m.tool, "tools") as provider,
        ):
            with self.assertRaises(ValueError):
                m.sealed()
            provider.assert_not_called()

    def test_parser_not_receipt(self):
        rows = np.array([[0, 4, 1, 1, 0, 1, 0, 0]])

        def fake(i, n, p, phase):
            self.assertEqual((i, n, p, phase), (0, 4, 0, "outcome"))
            return {"values": {"parser": 1}, "packet": {"receipt": {"outcome": 0}}}

        with (
            patch.object(m.evidence, "archive", side_effect=lambda p, fn, n: fn(0)),
            patch.object(m.tool, "hidden", return_value=(0, 0)),
            patch.object(m.stats, "analyze", return_value={"pass": True}) as score,
            patch.object(m.evidence, "save"),
        ):
            m.score({}, rows, fake)
            np.testing.assert_array_equal(score.call_args.args[1], [1])
