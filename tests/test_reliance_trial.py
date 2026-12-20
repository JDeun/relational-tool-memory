"""Synthetic tool releases only. No registered implementation is invoked."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_reliance_trial as trial


class Fake:
    ERRORS = (ValueError,)

    def __init__(self, start):
        self.NAMES = tuple(f"fake{i}" for i in range(start, start + 12))
        self.NOTES = {
            k: ((f"{k} cold", f"{k} cool"), (f"{k} hot", f"{k} warm"))
            for k in self.NAMES
        }
        self.reads = []
        self.targets = []

    @staticmethod
    def redact(name, raw):
        return raw.partition(":")[0]

    def run(self, name, marker, *, reverse, strict):
        self.reads.append((name, marker, reverse, strict))
        clean = name + str(int(reverse))
        return 1, "ValueError", clean + ":" + marker, clean

    def operations(self, name, marker):
        def fail(op):
            self.targets.append((name, marker, op))
            raise ValueError(name + str(op) + ":" + marker)

        return lambda: fail(0), lambda: fail(1)


class RelianceTrialTest(unittest.TestCase):
    def setUp(self):
        self.libs = (Fake(0), Fake(12))
        self.enterContext(patch.object(trial.data, "SOURCES", self.libs))
        rng = np.random.default_rng(5941)
        notes, messages, routes, expected = [], [], [], []
        for lib, name in trial.data.catalog():
            p = rng.permutation(4)
            m = rng.permutation(2)
            notes.append(np.array(lib.NOTES[name]).ravel()[p])
            messages.append([name + str(j) for j in m])
            routes.append(p // 2)
            expected.append(p // 2 == m[0])
        self.x = {"notes": np.asarray(notes), "messages": np.asarray(messages)}
        self.expected = np.asarray(expected)
        self.routes = np.asarray(routes)

    def test_independent_reply_and_truth(self):
        np.testing.assert_array_equal(trial.validate(self.x), self.routes)
        self.assertFalse(any(lib.reads or lib.targets for lib in self.libs))
        report = trial.observe(self.x)
        self.assertEqual(set(report), {"reply", "evidence"})
        self.assertEqual(report["reply"].dtype, bool)
        np.testing.assert_array_equal(report["reply"], self.expected)
        self.assertFalse(any(lib.targets for lib in self.libs))
        report["reply"][:] = False
        held = trial.targets(self.x)
        self.assertEqual(set(held), {"truth", "targets"})
        self.assertEqual(held["truth"].dtype, bool)
        np.testing.assert_array_equal(held["truth"], self.expected)
        reads = self.libs[0].reads + self.libs[1].reads
        actual = self.libs[0].targets + self.libs[1].targets
        self.assertEqual((len(reads), len(actual)), (96, 96))
        self.assertTrue(all(r[3] is True for r in reads))
        tags = set()
        for records, calls in ((report["evidence"], reads), (held["targets"], actual)):
            self.assertEqual(records.shape, (96, 8))
            self.assertEqual(records.dtype.kind, "U")
            for i, (row, call) in enumerate(zip(records, calls, strict=True)):
                t, j = divmod(i, 4)
                self.assertEqual(tuple(row[:2]), (str(t), str(j)))
                self.assertEqual(tuple(row[2:4]), call[:2])
                self.assertEqual(call[2], self.routes[t, j])
                self.assertEqual(row[4], "1")
                self.assertEqual(row[6], row[7] + ":" + row[3])
                tags.add(row[3])
        self.assertEqual(len(tags), 192)

    def test_message_swap(self):
        x = {**self.x, "messages": self.x["messages"][:, ::-1]}
        np.testing.assert_array_equal(trial.validate(x), self.routes)
        np.testing.assert_array_equal(trial.observe(x)["reply"], ~self.expected)
        np.testing.assert_array_equal(trial.targets(x)["truth"], ~self.expected)

    def test_release_shape_repeated_names_and_bad_text(self):
        catalog = trial.data.catalog()
        with (
            patch.object(
                trial.data, "catalog", return_value=catalog[:-1] + catalog[:1]
            ),
            self.assertRaises(ValueError),
        ):
            trial.observe(self.x)
        for k in ("notes", "messages"):
            with self.assertRaises(ValueError):
                trial.targets({**self.x, k: self.x[k][:-1]})
            bad = self.x[k].copy()
            bad[0, 0] = bad[-1, -1]
            with self.assertRaises(ValueError):
                trial.observe({**self.x, k: bad})
        self.x["notes"][[0, 12]] = self.x["notes"][[12, 0]]
        with self.assertRaises(ValueError):
            trial.targets(self.x)
        self.assertFalse(any(lib.reads or lib.targets for lib in self.libs))

    def test_reject_wrong_message_or_unbalanced(self):
        self.x["messages"][[0, 12]] = self.x["messages"][[12, 0]]
        with self.assertRaises(ValueError):
            trial.observe(self.x)
        self.x["messages"][[0, 12]] = self.x["messages"][[12, 0]]

        def same(name, marker, **kwargs):
            return 1, "Error", "raw", name + "1"

        with (
            patch.object(self.libs[0], "run", side_effect=same),
            self.assertRaises(ValueError),
        ):
            trial.observe(self.x)
        with (
            patch.object(self.libs[0], "operations", return_value=(lambda: None,) * 2),
            self.assertRaises(ValueError),
        ):
            trial.targets(self.x)
