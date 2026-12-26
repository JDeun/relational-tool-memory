"""Check the new retrieval fixtures against historical observations only."""

import re
import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
import rtm_identifier_trial as trial
import rtm_prefix_transfer_data as prior
import rtm_retrieval_native as m

PREFIX = "cf15326c60a6dd219264d0ed40c031c579ed1935cbd2a510daae67d8ffbc10c8"


class RetrievalNativeTest(unittest.TestCase):
    def test_independent_text(self):
        names = (
            prior.old.NAMES
            + prior.prior.prior.novel.NAMES
            + prior.prior.native.NAMES
            + prior.native.NAMES
            + m.NAMES
        )
        self.assertEqual(m.MARKERS, ("birch", "buttercup"))
        self.assertEqual(tuple(m.NOTES), m.NAMES)
        self.assertEqual(len(m.NAMES), 12)
        self.assertEqual(len(names), 76)
        self.assertEqual(len(set(names)), 76)
        old, second, third = prior._history()
        fourth = prior.io.load(prior.DEST, PREFIX)
        for key, shape in (("messages", (28, 2)), ("notes", (28, 2, 2))):
            self.assertEqual(fourth[key].shape, shape)
            np.testing.assert_array_equal(fourth[key][:16], old[key][:16])
        messages = np.array(
            [
                [m.run(name, "birch", False, s)[-1] for s in (True, False)]
                for name in m.NAMES
            ]
        )
        notes = np.array([m.NOTES[name] for name in m.NAMES])
        self.assertEqual(notes.shape, (12, 2, 2))
        for key, new, count in (("messages", messages, 128), ("notes", notes, 256)):
            previous = np.concatenate(
                (old[key], second[key][16:], third[key][16:], fourth[key][16:])
            )
            historical = {s.casefold().rstrip(".") for s in previous.flat}
            current = {s.casefold().rstrip(".") for s in new.flat}
            self.assertEqual(len(historical), count)
            self.assertEqual(len(historical | current), count + new.size)
        module = re.compile(r"\b(?:" + "|".join(m.NAMES) + r")\b", re.IGNORECASE)
        for note in notes.flat:
            self.assertTrue(5 <= len(note.split()) <= 13, note)
            self.assertNotIn(".", note)
            self.assertNotRegex(note, module)
            self.assertNotRegex(note, r"\b(?:A|B)\b")
            self.assertNotRegex(
                note.lower(),
                r"\b(first|second|order|stage|strict|permissive|answer|reverse)\b",
            )
            for text in messages.flat:
                self.assertNotIn(text.casefold(), note.casefold())

    def test_actual_operations_and_diagnostic_orientation(self):
        for name in m.NAMES:
            pair = [m.run(name, "birch", False, s)[-1] for s in (True, False)]
            for marker in (*m.MARKERS, "x", "cedarjd", "mapletreexy"):
                for i, op in enumerate(m.operations(name, marker)):
                    with self.assertRaises(m.ERRORS) as caught:
                        op()
                    exc = caught.exception
                    raw = str(exc)
                    clean = m.redact(name, raw)
                    self.assertTrue(clean.strip())
                    self.assertEqual(clean, pair[i])
                    self.assertNotIn(name, clean.lower())
                    self.assertNotIn(type(exc).__name__, clean)
                    for text in m.NOTES[name][i]:
                        self.assertNotIn(type(exc).__name__, text)
                        self.assertNotIn(raw.casefold(), text.casefold())
                    for reverse in (False, True):
                        strict = i == int(reverse)
                        observed = m.run(name, marker, reverse, strict)
                        self.assertEqual(
                            observed, (2 - int(strict), type(exc).__name__, raw, clean)
                        )

    def test_every_tag_preserves_class_and_message(self):
        markers = [
            trial.base.tag(kind, index)
            for kind in ("cedar", "mapletree")
            for index in range(26**2)
        ]
        self.assertEqual(len(set(markers)), 1352)
        for name in m.NAMES:
            canonical = [m.run(name, "birch", rev, True) for rev in (False, True)]
            pair = [row[-1] for row in canonical]
            for marker in ("buttercup", *markers):
                for rev, expected in enumerate(canonical):
                    event = m.run(name, marker, bool(rev), True)
                    self.assertEqual(event[1], expected[1])
                    self.assertEqual(event[-1], expected[-1])
                    self.assertEqual(trial.base.identify(pair, event, marker), 1 - rev)
                    self.assertEqual(
                        trial.base.identify(pair[::-1], event, marker), rev
                    )

    def test_visibility(self):
        pair = m.operations("ast", "birch")
        calls = []

        def invoke(i):
            calls.append(i)
            pair[i]()

        with patch.object(
            m, "operations", return_value=(lambda: invoke(0), lambda: invoke(1))
        ):
            for rev, strict in product((False, True), repeat=2):
                calls.clear()
                m.run("ast", "birch", rev, strict)
                order = [1, 0] if rev else [0, 1]
                self.assertEqual(calls, order[:1] if strict else order)

    def test_invalid_inputs(self):
        for marker in ("", "Birch", "two2", "ab/c", "Ω", "x\n", None):
            with self.assertRaises(ValueError):
                m.operations("ast", marker)
        with self.assertRaises(KeyError):
            m.operations("other", "birch")
