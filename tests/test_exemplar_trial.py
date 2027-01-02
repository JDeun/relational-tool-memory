"""Fake releases only, with independently shuffled notes and message slots."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_exemplar_trial as trial


class Fake:
    ERRORS = (ValueError,)

    def __init__(self, start, count):
        self.NAMES = tuple(f"fake{i}" for i in range(start, start + count))
        self.NOTES = {
            name: ((f"{name} rise", f"{name} up"), (f"{name} fall", f"{name} down"))
            for name in self.NAMES
        }
        self.reads = []
        self.actual = []

    @staticmethod
    def redact(name, raw):
        return raw.split(":")[0]

    def run(self, name, marker, *, reverse, strict):
        self.reads.append((name, marker, reverse, strict))
        clean = name + ("red" if reverse else "blue")
        return 1, "ValueError", clean + ":" + marker, clean

    def operations(self, name, marker):
        def invoke(tag):
            self.actual.append((name, marker, tag))
            raise ValueError(name + tag + ":" + marker)

        return lambda: invoke("blue"), lambda: invoke("red")


class ExemplarTest(unittest.TestCase):
    def setUp(self):
        self.libs = (Fake(0, 16), Fake(16, 12), Fake(28, 12))
        self.enterContext(patch.object(trial, "GROUPS", self.libs))
        rng = np.random.default_rng(5931)
        history, notes, messages, routes, y = [], [], [], [], []
        for lib in self.libs:
            for name in lib.NAMES:
                pair = [name + "blue", name + "red"]
                d = rng.permutation(4)
                m = int(rng.integers(2))
                notes.append(np.array(lib.NOTES[name]).ravel()[d])
                messages.append(pair[::-1] if m else pair)
                routes.append(d // 2)
                y.append(d // 2 == m)
                if lib is self.libs[0]:
                    for tag in ("birch", "buttercup"):
                        for i, clean in enumerate(pair):
                            history.append(
                                (name, tag, i == 0, i + 1, "E", "raw", clean)
                            )
        self.x = {"notes": np.asarray(notes), "messages": np.asarray(messages)}
        self.expected = np.asarray(y)
        self.ops = np.asarray(routes)
        self.rows = np.asarray(history, dtype=str).reshape(16, 2, 2, 7)
        self.load = self.enterContext(
            patch.object(trial.base.data.io, "load", return_value={"rows": self.rows})
        )

    def test_exact_matching_and_dev_only_labels(self):
        np.testing.assert_array_equal(trial.validate(self.x), self.ops)
        self.load.assert_not_called()
        self.x["notes"][16:] = "hidden"
        labels = trial.training(self.x)
        self.assertEqual(labels.dtype, bool)
        np.testing.assert_array_equal(labels, self.expected[:16])
        self.load.assert_called_once_with(trial.base.data.DEST, trial.base.OLD)
        for lib in self.libs:
            self.assertFalse(lib.reads or lib.actual)
        self.rows[2, 1, 1, 0] = "mismatch"
        with self.assertRaises(ValueError):
            trial.training(self.x)

    def test_independent_calls_and_markers(self):
        observed = trial.observe(self.x)
        self.assertEqual(set(observed), {"reply", "evidence"})
        self.assertEqual(observed["reply"].dtype, bool)
        np.testing.assert_array_equal(observed["reply"], self.expected[16:])
        self.assertFalse(any(lib.actual for lib in self.libs))
        reads = self.libs[1].reads + self.libs[2].reads
        self.assertEqual(len(reads), 96)
        self.assertTrue(all(r[-1] is True for r in reads))
        np.testing.assert_array_equal([r[2] for r in reads], self.ops[16:].ravel())
        observed["reply"][:] = False
        held = trial.targets(self.x)
        self.assertEqual(set(held), {"truth", "targets"})
        np.testing.assert_array_equal(held["truth"], self.expected[16:])
        self.assertEqual(held["truth"].dtype, bool)
        self.assertEqual(len(self.libs[1].reads + self.libs[2].reads), 96)
        self.assertFalse(self.libs[0].reads or self.libs[0].actual)
        calls = self.libs[1].actual + self.libs[2].actual
        self.assertEqual(len(calls), 96)
        markers = set()
        for logs, prefix in (
            (observed["evidence"], "willowtwig"),
            (held["targets"], "silverfern"),
        ):
            self.assertEqual(logs.shape, (96, len(trial.COLUMNS)))
            for j, row in enumerate(logs):
                marker = trial.base.tag(prefix, j)
                self.assertEqual(row[3], marker)
                self.assertEqual(row[6], row[7] + ":" + marker)
                self.assertEqual(tuple(map(int, row[:2])), divmod(j, 4))
                markers.add(marker)
        self.assertEqual(len(markers), 192)
        self.load.assert_not_called()

    def test_slot_swap_changes_only_the_answer(self):
        reversed_slots = {**self.x, "messages": self.x["messages"][:, ::-1]}
        np.testing.assert_array_equal(trial.validate(reversed_slots), self.ops)
        np.testing.assert_array_equal(
            trial.training(reversed_slots), ~self.expected[:16]
        )
        np.testing.assert_array_equal(
            trial.observe(reversed_slots)["reply"], ~self.expected[16:]
        )
        np.testing.assert_array_equal(
            trial.targets(reversed_slots)["truth"], ~self.expected[16:]
        )

    def test_no_fixed_positions_and_invalid_tool_records(self):
        self.x["notes"][[17, 18]] = self.x["notes"][[18, 17]]
        with self.assertRaises(ValueError):
            trial.observe(self.x)
        self.assertFalse(any(lib.reads for lib in self.libs))
        self.x["notes"][[17, 18]] = self.x["notes"][[18, 17]]
        self.x["messages"][29] = "unrelated"
        with self.assertRaises(ValueError):
            trial.targets(self.x)
        self.assertFalse(any(lib.actual for lib in self.libs))

    def test_reject_unbalanced_replies_or_missing_target(self):
        def constant(name, marker, **kwargs):
            return 1, "E", "raw", name + "red"

        with (
            patch.object(self.libs[1], "run", side_effect=constant),
            self.assertRaises(ValueError),
        ):
            trial.observe(self.x)
        with (
            patch.object(self.libs[1], "operations", return_value=(lambda: None,) * 2),
            self.assertRaises(ValueError),
        ):
            trial.targets(self.x)
