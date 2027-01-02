"""Tiny independent streams and native R436 preview accounting."""

import unittest
from itertools import product
from unittest.mock import call, patch

import numpy as np
import rtm_repair_memoquotaaudit_cases as cases


class AuditCases(unittest.TestCase):
    def test_conditional_law(self):
        for old, flag, normal in product((0, 1), repeat=3):
            modes = [cases._ambiguous(old, flag, normal, k) for k in range(8)]
            self.assertEqual(set(modes), {2, 3})
            matches = sum((m == 3) == (old != flag) for m in modes)
            self.assertEqual(matches, 7 if normal else 1)

    def test_streams_and_actual_calls(self):
        n, ticks = 6, 5
        with patch.object(cases, "accepts", wraps=cases.accepts) as native:
            d = cases.build(113, n, ticks)
        shapes = {
            "public": (n, ticks, 8, 6),
            "audit": (n, ticks - 1, 5),
            "state": (n, ticks, 2),
            "kind": (n,),
            "mode": (n, ticks, 8),
            "auditMode": (n, ticks - 1),
        }
        self.assertEqual(set(d), set(shapes))
        for key, shape in shapes.items():
            self.assertEqual(d[key].shape, shape)
            self.assertEqual(d[key].dtype.kind, "i")
        for key in ("public", "audit", "state", "kind"):
            self.assertTrue(np.isin(d[key], (0, 1)).all())
        self.assertEqual(set(d["kind"]), {0, 1})
        shared = d["state"][d["kind"] == 0]
        separate = d["state"][d["kind"] == 1]
        np.testing.assert_array_equal(shared[..., 0], shared[..., 1])
        self.assertTrue((separate[..., 0] != separate[..., 1]).any())
        self.assertTrue(np.diff(d["state"], axis=1).any())
        for i, j in np.ndindex(n, ticks):
            t, _, _, _, current, probe = d["public"][i, j].T
            m = d["mode"][i, j]
            np.testing.assert_array_equal(current, m != 0)
            np.testing.assert_array_equal(probe, m != 1)
            for provider in (0, 1):
                np.testing.assert_array_equal(
                    np.sort(np.minimum(m[t == provider], 2)), [0, 1, 2, 2]
                )
        # A fixed 16-configuration catalogue costs 32 previews. Every audit
        # thereafter must call the native policy, even on repeated arguments.
        self.assertEqual(native.call_count, 32 + n * (ticks - 1))
        self.assertTrue(np.isin(d["auditMode"], (2, 3)).all())
        expected = []
        for i, j in np.ndindex(n, ticks - 1):
            t, p, _, _, receipt = d["audit"][i, j]
            m = d["auditMode"][i, j]
            self.assertEqual(t, j % 2)
            self.assertEqual(receipt, m == 3)
            lane = ("amber", "slate")[p]
            expected.append(call(("openapi", "mcp")[t], "south", lane, m, lane, 7))
        self.assertEqual(native.call_args_list[32:], expected)

    def test_audit_receipt_is_separate_from_scored_requests(self):
        native = cases.accepts

        def altered(*args):
            result = native(*args)
            return not result if args[-1] == 7 else result

        before = cases.build(419, 2, 3)
        with patch.object(cases, "accepts", side_effect=altered):
            after = cases.build(419, 2, 3)
        for key in before:
            if key != "audit":
                np.testing.assert_array_equal(before[key], after[key])
        np.testing.assert_array_equal(before["audit"][..., :4], after["audit"][..., :4])
        np.testing.assert_array_equal(
            before["audit"][..., 4], 1 - after["audit"][..., 4]
        )

    def test_no_audit_after_last_block(self):
        with patch.object(cases, "accepts", wraps=cases.accepts) as native:
            d = cases.build(719, 1, 1)
        self.assertEqual(native.call_count, 32)
        self.assertEqual(d["audit"].shape, (1, 0, 5))
        self.assertEqual(d["auditMode"].shape, (1, 0))
        for n, ticks in ((0, 4), (2, 0), (True, 1), (1, 2.0)):
            with self.assertRaises(ValueError):
                cases.build(719, n, ticks)
