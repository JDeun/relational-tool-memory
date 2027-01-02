import csv
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_exampleprobe_policy as p


class ConflictActions(unittest.TestCase):
    def test_fallback(self):
        groups = np.array([0, 0])
        parsed = np.array([["[3,-4]", "7"], ["", ""]])
        normal = np.array([["a", "b", "[5,-3]"]])
        active, reply, bad = p.outcomes(groups, parsed, normal)
        np.testing.assert_array_equal(reply, [["7", "8"], ["1", "2"]])
        x = p.decide(
            np.array([[[-1, 1]]]),
            np.array([[1, 1], [-1, -1]]),
            active,
            reply,
            bad,
            parsed[:, 1],
        )
        np.testing.assert_array_equal(x[0, :, 0, 0], [[-1, 1], [1, -1]])
        np.testing.assert_array_equal(x[1, :, 0, 0], [[1, 1], [-1, -1]])

    def test_order_check(self):
        with (
            patch.object(p, "parse", side_effect=[("x", "y"), None]),
            self.assertRaises(ValueError),
        ):
            p.operands([("a", "b")])

    def test_failure_spends_call(self):
        with patch.object(p, "first_position", side_effect=csv.Error()) as call:
            active, replies, bad = p.outcomes([0], np.array([["x", "y"]]), None)
        self.assertEqual(call.call_count, 2)
        self.assertTrue(bad.all())
        x = p.decide(
            np.ones((1, 1, 1)),
            np.array([[1], [-1]]),
            active,
            replies,
            bad,
            np.array(["y"]),
        )
        self.assertTrue((x[1] == 0).all())
