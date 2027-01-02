"""Validate the fresh diagnostics against only the five observation collections."""

import copyreg
import re
import sys
import unittest
import warnings
from itertools import product
from unittest.mock import patch

import numpy as np
import rtm_concordance_native as m
import rtm_retrieval_data as old

LOCK = "15f7d335f7ff9a7da5b590f0b7e01f77cbf4218e982234e347afe88d6a878493"


class ConcordanceNativeTest(unittest.TestCase):
    def test_distinct_tools_messages_and_notes(self):
        prior = old.prior
        names = (
            prior.old.NAMES
            + prior.prior.prior.novel.NAMES
            + prior.prior.native.NAMES
            + prior.native.NAMES
            + old.native.NAMES
        )
        self.assertEqual(tuple(m.NOTES), m.NAMES)
        self.assertEqual(len(m.NAMES), 12)
        self.assertTrue(set(m.NAMES) <= sys.stdlib_module_names)
        self.assertEqual(len(set(names + m.NAMES)), 88)
        history = (
            *prior._history(),
            old.io.load(prior.DEST, old.BEFORE),
            old.io.load(old.DEST, LOCK),
        )
        messages = np.array(
            [
                [m.run(name, m.MARKERS[0], rev, True)[-1] for rev in (False, True)]
                for name in m.NAMES
            ]
        )
        notes = np.array([m.NOTES[name] for name in m.NAMES])
        self.assertEqual(notes.shape, (12, 2, 2))
        for key, fresh, count in (("messages", messages, 152), ("notes", notes, 304)):
            earlier = {
                s.rstrip(".").casefold()
                for i, v in enumerate(history)
                for s in v[key][16 if i else 0 :].flat
            }
            self.assertEqual(len(earlier), count)
            self.assertEqual(
                len(earlier | {s.rstrip(".").casefold() for s in fresh.flat}),
                count + fresh.size,
            )
        module = re.compile(r"\b(?:" + "|".join(m.NAMES) + r")\b", re.IGNORECASE)
        for note in notes.flat:
            self.assertRegex(note, r"^[A-Z][a-z ]+$")
            self.assertTrue(5 <= len(note.split()) <= 13, note)
            self.assertNotRegex(note, module)
            self.assertNotRegex(note, r"\b(?:A|B)\b")
            self.assertNotRegex(
                note.lower(),
                r"\b(first|second|order|stage|strict|permissive|answer|reverse)\b",
            )
            for text in messages.flat:
                self.assertNotIn(text.casefold(), note.casefold())

    def test_both_operations_and_all_visibility_settings(self):
        registry = copyreg.dispatch_table.copy()
        filters = warnings.filters.copy()
        for name in m.NAMES:
            for i, op in enumerate(m.operations(name, m.MARKERS[0])):
                with self.assertRaises(m.ERRORS) as caught:
                    op()
                klass = type(caught.exception).__name__
                raw = str(caught.exception)
                clean = m.redact(name, raw)
                self.assertTrue(clean.strip())
                self.assertNotIn(name, clean.lower())
                self.assertNotIn(klass, clean)
                for note in m.NOTES[name][i]:
                    self.assertNotIn(klass, note)
                    self.assertNotIn(raw.casefold(), note.casefold())
                for marker in (*m.MARKERS, "x", "cedarba", "mapletreezz"):
                    for rev in (False, True):
                        strict = int(rev) == i
                        self.assertEqual(
                            m.run(name, marker, rev, strict),
                            (2 - int(strict), klass, raw, clean),
                        )
        self.assertEqual(registry, copyreg.dispatch_table)
        self.assertEqual(filters, warnings.filters)

    def test_stable_marker_and_runtime_tags(self):
        self.assertEqual(len(set(m.MARKERS)), 2)
        # The earlier trials encode item numbers using two lowercase letters.
        tags = [
            prefix + a + b
            for prefix, a, b in product(
                ("cedar", "mapletree"), "ab", "abcdefghijklmnopqrstuvwxyz"
            )
        ]
        for name in m.NAMES:
            for rev in (False, True):
                event = m.run(name, m.MARKERS[0], rev, True)
                for tag in (*m.MARKERS, *tags):
                    self.assertNotIn(tag, event[-1])
                    self.assertEqual(m.run(name, tag, rev, True), event)

    def test_stop_after_visible_error(self):
        calls = []
        pair = m.operations("html", m.MARKERS[0])

        def perform(i):
            calls.append(i)
            pair[i]()

        with patch.object(
            m, "operations", return_value=(lambda: perform(0), lambda: perform(1))
        ):
            for rev, strict in product((False, True), repeat=2):
                calls.clear()
                m.run("html", m.MARKERS[0], rev, strict)
                order = [1, 0] if rev else [0, 1]
                self.assertEqual(calls, order[:1] if strict else order)

    def test_bad_inputs(self):
        for marker in ("", "Mixed", "x2", "a/b", "π", "x\n", None):
            with self.assertRaises(ValueError):
                m.operations("html", marker)
        with self.assertRaises(KeyError):
            m.operations("unregistered", "larch")
