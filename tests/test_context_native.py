"""Verify context descriptions, native failures and the absence of answer labels."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_context_native as m
import rtm_failure_log_fresh as fresh
import rtm_failure_log_messages as previous


class NativeContextTest(unittest.TestCase):
    def test_distinct_unseen_failures(self):
        self.assertEqual(len(set(m.NAMES)), 12)
        old_names = set(previous.NAMES) | set(fresh.NAMES)
        self.assertFalse(old_names.intersection(m.NAMES))
        old = {row[-1].casefold() for row in previous.collect()}
        old.update(s.casefold() for s in fresh.collect()[..., -1].flat)
        rows = m.collect()
        self.assertEqual(rows.shape, (12, 2, 2, 2, 8))
        actual = {s.casefold() for s in rows[..., -1].flat}
        self.assertEqual(len(actual), 24)
        self.assertFalse(old.intersection(actual))
        np.testing.assert_array_equal(rows[:, :, 0, :, 5:], rows[:, :, 1, ::-1, 5:])

    def test_native_sources(self):
        for name in m.NAMES:
            expected = []
            for marker in ("birch", "sequoia", "buttercup", "x"):
                for j, op in enumerate(m.operations(name, marker)):
                    with self.assertRaises(m.ERRORS) as caught:
                        op()
                    exc = caught.exception
                    clean = m.redact(name, str(exc))
                    if marker == "birch":
                        expected.append(clean)
                    self.assertEqual(clean, expected[j])
                    self.assertNotRegex(clean, r"(?i)birch|sequoia|buttercup")
                    self.assertNotIn(type(exc).__name__, clean)
                    self.assertNotIn(name, clean.lower())
                    self.assertIn(clean.split()[0], str(exc))
                    for reverse in (False, True):
                        strict = j == int(reverse)
                        result = m.run(name, marker, reverse, strict)
                        self.assertEqual(
                            result,
                            (1 if strict else 2, type(exc).__name__, str(exc), clean),
                        )
            self.assertNotEqual(*expected)

    def test_separate_notes(self):
        self.assertEqual(set(m.NAMES), set(m.NOTES))
        texts = set()
        for name in m.NAMES:
            self.assertEqual(len(m.NOTES[name]), 2)
            for j, pair in enumerate(m.NOTES[name]):
                self.assertEqual(len(pair), 2)
                log = m.run(name, "sequoia", False, j == 0)[-1]
                for note in pair:
                    self.assertTrue(5 <= len(note.split()) <= 13, note)
                    self.assertNotIn(log.casefold(), note.casefold())
                    self.assertNotRegex(
                        note,
                        r"(?i)\b(first|second|order|strict|permissive|beforehand|reverse|stage|answer)\b",
                    )
                    texts.add(note)
        self.assertEqual(len(texts), 48)

    def test_stop_after_first_visible_exception(self):
        actual = m.operations("purepath", "sequoia")
        calls = []

        def invoke(index):
            calls.append(index)
            actual[index]()

        with patch.object(
            m, "operations", return_value=(lambda: invoke(0), lambda: invoke(1))
        ):
            for rev in (False, True):
                for strict in (False, True):
                    calls.clear()
                    m.run("purepath", "sequoia", rev, strict)
                    order = [1, 0] if rev else [0, 1]
                    self.assertEqual(calls, order[:1] if strict else order)

    def test_invalid_inputs(self):
        for value in ("", "foo/bar", "Upper", "x2", "ω", "word\n", None):
            with self.assertRaises(ValueError):
                m.run("purepath", value, False, True)
        with self.assertRaises(KeyError):
            m.run("unused", "birch", False, True)
        rows = m.collect()
        for index, value in (
            (0, "other"),
            (4, "1"),
            (5, ""),
            (6, "wrong"),
            (7, "birch"),
        ):
            changed = rows.copy()
            changed[0, 0, 0, 0, index] = value
            with self.assertRaises(ValueError):
                m.validate(changed)
