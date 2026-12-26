"""Exercise the versioned wrapper using only artificial histories and fake tools."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_identifier_trial as trial


class FakeTools:
    ERRORS = (ValueError,)

    def __init__(self):
        self.calls = []

    @staticmethod
    def redact(name, raw):
        return raw.split(":")[0]

    def run(self, name, marker, *, reverse, strict):
        self.calls.append(("check", name, marker, reverse, strict))
        return (1, "ValueError", "oak:" + marker, "oak")

    def operations(self, name, marker):
        def call(text):
            self.calls.append(("target", name, marker, text))
            raise ValueError(text + ":" + marker)

        return lambda: call("oak"), lambda: call("elm")


class IdentifierTrialTest(unittest.TestCase):
    def setUp(self):
        self.tools = FakeTools()
        self.enterContext(patch.object(trial.data, "native", self.tools))
        self.op = np.random.default_rng(528).integers(2, size=48)
        self.requests = [
            (f"fake{i}", int(op), ["oak", "elm"]) for i, op in enumerate(self.op)
        ]
        self.load = self.enterContext(
            patch.object(trial.base, "cases", return_value=self.requests)
        )
        self.mask = np.zeros((3, 2, 48), bool)
        self.mask[0, 0, ::4] = True
        self.mask[0, 1, 31] = True
        self.mask[1, 0, 9:14] = True

    def test_purchase_then_independent_operations(self):
        out = trial.execute(self.mask)
        self.load.assert_called_once_with(self.tools, trial.data.DEST, trial.OLD)
        count = 2 * self.mask.sum()
        self.assertEqual(out["checks"].shape, (count, 11))
        self.assertEqual(out["targets"].shape, (192, 10))
        self.assertEqual(out["reply"].shape, (3, 2, 2, 48))
        self.assertEqual(out["truth"].shape, (2, 2, 48))
        calls = self.tools.calls
        self.assertEqual(len(calls), count + 192)
        for event, call in zip(out["checks"], calls[:count], strict=True):
            method, direction, flip, i = map(int, event[:4])
            self.assertTrue(self.mask[method, direction, i])
            self.assertEqual(call, ("check", f"fake{i}", event[5], False, True))
            self.assertRegex(event[5], "^cedar[a-z]{2}$")
            self.assertEqual(event[8], "oak:" + event[5])
            self.assertEqual(int(event[-1]), int(direction == flip))
        for event, call in zip(out["targets"], calls[count:], strict=True):
            direction, flip, i = map(int, event[:3])
            text = ("oak", "elm")[self.op[i]]
            self.assertEqual(call, ("target", f"fake{i}", event[4], text))
            self.assertRegex(event[4], "^mapletree[a-z]{2}$")
            self.assertEqual(event[7], text + ":" + event[4])
            self.assertEqual(int(event[-1]), out["truth"][direction, flip, i])
        for flip in (0, 1):
            np.testing.assert_array_equal(
                out["reply"][:, :, flip], np.where(self.mask, flip, 2)
            )
        expected = 1 - self.op
        np.testing.assert_array_equal(
            out["truth"], [[expected, self.op], [self.op, expected]]
        )

    def test_target_identity_never_enters_check(self):
        first = trial.execute(self.mask)
        self.load.return_value = [(n, 1 - op, p) for n, op, p in self.requests]
        other = trial.execute(self.mask)
        for key in ("checks", "reply"):
            np.testing.assert_array_equal(first[key], other[key])
        np.testing.assert_array_equal(first["truth"], 1 - other["truth"])

    def test_reply_depends_on_issued_code(self):
        issue = trial._issue

        def override(pair, current, record, marker):
            if marker.startswith("cedar"):
                return 0
            return issue(pair, current, record, marker)

        with patch.object(trial, "_issue", side_effect=override):
            reply = trial.execute(self.mask)["reply"]
        for direction, flip in np.ndindex(2, 2):
            np.testing.assert_array_equal(
                reply[:, direction, flip],
                np.where(self.mask[:, direction], 1 - direction, 2),
            )

    def test_no_checks(self):
        out = trial.execute(np.zeros_like(self.mask))
        self.assertEqual(out["checks"].shape, (0, 11))
        self.assertTrue((out["reply"] == 2).all())
        self.assertEqual(len(self.tools.calls), 192)

    def test_invalid_plans_never_reach_tools(self):
        for bad in (
            self.mask[:, 0],
            self.mask[..., :-1],
            self.mask[:0],
            self.mask.astype(int),
            np.ones_like(self.mask),
        ):
            with self.assertRaises(ValueError):
                trial.execute(bad)
        self.load.assert_not_called()
        self.assertFalse(self.tools.calls)

    def test_unrecognized_diagnostics_and_missing_exception(self):
        for record in ((2, "E", "oak", "oak"), (1, "E", "alien", "alien")):
            with (
                patch.object(self.tools, "run", return_value=record),
                self.assertRaises(ValueError),
            ):
                trial.execute(self.mask)
        self.assertFalse(self.tools.calls)
        with (
            patch.object(self.tools, "operations", return_value=(lambda: None,) * 2),
            self.assertRaises(ValueError),
        ):
            trial.execute(np.zeros_like(self.mask))

    def test_marker_leak_and_nonbinary_code(self):
        record = (1, "E", "cedaraa", "cedaraa")
        with self.assertRaises(ValueError):
            trial._issue(["cedaraa", "elm"], 0, record, "cedaraa")
        with self.assertRaises(ValueError):
            trial._decode(0, 2)
