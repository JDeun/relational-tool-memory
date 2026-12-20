"""Validate the unseen context fixtures without forecasts or model calls."""

import unittest
from itertools import product
from string import ascii_lowercase
from unittest.mock import patch

import rtm_context_development as development
import rtm_context_native as native
import rtm_context_novel as novel

SOURCES = (development, native, novel)


def diagnostics(marker):
    return tuple(
        source.run(name, marker, False, strict)[-1]
        for source in SOURCES
        for name in source.NAMES
        for strict in (True, False)
    )


class NovelTest(unittest.TestCase):
    def test_unique_tasks_and_descriptions(self):
        names = [name for source in SOURCES for name in source.NAMES]
        self.assertEqual(len(names), 40)
        self.assertEqual(len(set(names)), 40)
        self.assertEqual(len(novel.NAMES), 12)
        self.assertEqual(novel.MARKERS, ("birch", "buttercup"))
        self.assertEqual(tuple(novel.NOTES), novel.NAMES)
        notes = [
            text.casefold().rstrip(".")
            for source in SOURCES
            for name in source.NAMES
            for pair in source.NOTES[name]
            for text in pair
        ]
        self.assertEqual(len(notes), 160)
        self.assertEqual(len(set(notes)), 160)
        messages = diagnostics("birch")
        self.assertEqual(len(messages), 80)
        self.assertEqual(len({m.casefold() for m in messages}), 80)
        for cases in novel.NOTES.values():
            self.assertEqual(len(cases), 2)
            for pair in cases:
                self.assertEqual(len(pair), 2)
                for note in pair:
                    self.assertTrue(5 <= len(note.split()) <= 13, note)
                    self.assertNotIn(".", note)
                    self.assertNotRegex(note, r"\b(?:A|B)\b")
                    self.assertNotRegex(
                        note.lower(),
                        r"\b(first|second|order|stage|answer|reverse|strict|permissive)\b",
                    )
                    for message in messages:
                        self.assertNotIn(message.casefold(), note.casefold())

    def test_marker_invariance_for_all_tools(self):
        expected = diagnostics("birch")
        self.assertEqual(diagnostics("buttercup"), expected)
        for prefix in ("cedar", "mapletree"):
            for a, b in product(ascii_lowercase, repeat=2):
                marker = prefix + a + b
                self.assertEqual(diagnostics(marker), expected, marker)

    def test_native_exceptions_in_both_orders(self):
        for name in novel.NAMES:
            for marker in (*novel.MARKERS, "cedarwe", "mapletreenq"):
                for i, op in enumerate(novel.operations(name, marker)):
                    with self.assertRaises(novel.ERRORS) as caught:
                        op()
                    exc = caught.exception
                    raw = str(exc)
                    clean = novel.redact(name, raw)
                    self.assertTrue(clean.strip())
                    self.assertIn(clean, raw)
                    self.assertNotIn(marker, clean)
                    self.assertNotIn(type(exc).__name__, clean)
                    for note in novel.NOTES[name][i]:
                        self.assertNotIn(marker, note.lower())
                        self.assertNotIn(type(exc).__name__, note)
                    for reverse in (False, True):
                        strict = i == int(reverse)
                        got = novel.run(name, marker, reverse, strict)
                        self.assertEqual(
                            got, (2 - int(strict), type(exc).__name__, raw, clean)
                        )

    def test_only_requested_operations_run(self):
        actual = novel.operations("io", "cedaraa")
        calls = []

        def invoke(index):
            calls.append(index)
            actual[index]()

        with patch.object(
            novel, "operations", return_value=(lambda: invoke(0), lambda: invoke(1))
        ):
            for reverse, strict in product((False, True), repeat=2):
                calls.clear()
                novel.run("io", "cedaraa", reverse, strict)
                order = [1, 0] if reverse else [0, 1]
                self.assertEqual(calls, order[:1] if strict else order)

    def test_invalid_inputs(self):
        for marker in ("", "Cedar", "foo/bar", "x1", "é", "a\n", None):
            with self.assertRaises(ValueError):
                novel.operations("io", marker)
        with self.assertRaises(KeyError):
            novel.operations("unknown", "cedarxx")
