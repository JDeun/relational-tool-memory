"""Check independent prefix fixtures with native calls and no learned outputs."""

import unittest
from itertools import product
from string import ascii_lowercase
from unittest.mock import patch

import rtm_context_development as dev
import rtm_context_native as native
import rtm_context_novel as novel
import rtm_identifier_native as identifier
import rtm_prefix_native as m

SOURCES = (dev, native, novel, identifier, m)


def messages(marker):
    return tuple(
        lib.run(name, marker, False, strict)[-1]
        for lib in SOURCES
        for name in lib.NAMES
        for strict in (True, False)
    )


class PrefixNativeTest(unittest.TestCase):
    def test_global_uniqueness(self):
        self.assertEqual(m.MARKERS, ("birch", "buttercup"))
        self.assertEqual(len(m.NAMES), 12)
        self.assertEqual(tuple(m.NOTES), m.NAMES)
        tools = [name for lib in SOURCES for name in lib.NAMES]
        self.assertEqual(len(tools), 64)
        self.assertEqual(len(set(tools)), 64)
        clean = messages("birch")
        self.assertEqual(len(clean), 128)
        self.assertEqual(len({s.casefold() for s in clean}), 128)
        notes = [
            s.casefold().rstrip(".")
            for lib in SOURCES
            for name in lib.NAMES
            for pair in lib.NOTES[name]
            for s in pair
        ]
        self.assertEqual(len(notes), 256)
        self.assertEqual(len(set(notes)), 256)
        for operations in m.NOTES.values():
            self.assertEqual(len(operations), 2)
            for pair in operations:
                self.assertEqual(len(pair), 2)
                for note in pair:
                    self.assertTrue(5 <= len(note.split()) <= 13, note)
                    self.assertNotIn(".", note)
                    self.assertNotRegex(note, r"\b(?:A|B)\b")
                    self.assertNotRegex(
                        note.casefold(),
                        r"\b(first|second|order|strict|permissive|stage|reverse|answer)\b",
                    )
                    for text in clean:
                        self.assertNotIn(text.casefold(), note.casefold())

    def test_every_marker_suffix(self):
        expected = messages("birch")
        self.assertEqual(messages("buttercup"), expected)
        for prefix in ("cedar", "mapletree"):
            for a, b in product(ascii_lowercase, repeat=2):
                marker = prefix + a + b
                self.assertEqual(messages(marker), expected, marker)

    def test_each_order_and_operation(self):
        for name in m.NAMES:
            for marker in (*m.MARKERS, "cedarwu", "mapletreejl", "ignore"):
                for i, op in enumerate(m.operations(name, marker)):
                    with self.assertRaises(m.ERRORS) as captured:
                        op()
                    exc = captured.exception
                    raw = str(exc)
                    clean = m.redact(name, raw)
                    self.assertTrue(clean.strip())
                    self.assertNotIn(marker, clean)
                    self.assertNotIn(name, clean.casefold())
                    self.assertNotIn(type(exc).__name__, clean)
                    for note in m.NOTES[name][i]:
                        self.assertNotIn(marker, note.casefold())
                        self.assertNotIn(type(exc).__name__, note)
                    for rev in (False, True):
                        strict = i == int(rev)
                        expected = (2 - int(strict), type(exc).__name__, raw, clean)
                        self.assertEqual(m.run(name, marker, rev, strict), expected)

    def test_stop_at_visible_diagnostic(self):
        actual = m.operations("sched", "birch")
        calls = []

        def invoke(i):
            calls.append(i)
            actual[i]()

        with patch.object(
            m, "operations", return_value=(lambda: invoke(0), lambda: invoke(1))
        ):
            for rev, strict in product((False, True), repeat=2):
                calls.clear()
                m.run("sched", "birch", rev, strict)
                order = [1, 0] if rev else [0, 1]
                self.assertEqual(calls, order[:1] if strict else order)

    def test_no_callbacks_or_background_activity(self):
        with (
            patch.object(m.threading.Thread, "start", side_effect=AssertionError),
            patch.object(m.sched.scheduler, "run", side_effect=AssertionError),
            patch.object(m.queue, "time", side_effect=AssertionError),
        ):
            for name in ("threading", "queue", "sched"):
                for op in m.operations(name, "cedarpq"):
                    with self.assertRaises(m.ERRORS):
                        op()

    def test_invalid_inputs(self):
        for marker in (None, "", "fox!", "abc2", "abc\n", "a/b", "ü", "ABC"):
            with self.assertRaises(ValueError):
                m.operations("threading", marker)
        with self.assertRaises(KeyError):
            m.operations("other", "birch")
