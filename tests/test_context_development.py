"""Check development descriptions against native operations without model outputs."""

import unittest
from itertools import product

import rtm_context_development as dev
import rtm_failure_log_fresh as fresh
import rtm_failure_log_messages as legacy

MARKERS = ("birch", "sequoia", "buttercup")


def _operation(name, marker, position):
    if name in legacy.NAMES:
        if position == 0:
            return legacy.first(name, True, marker)
        return legacy.second(name, marker)
    return fresh.operations(name, marker)[position]()


class TestContextDevelopment(unittest.TestCase):
    def test_names_and_description_pairs(self):
        self.assertEqual(dev.NAMES, legacy.NAMES + fresh.NAMES)
        self.assertEqual(len(dev.NAMES), 16)
        self.assertEqual(tuple(dev.NOTES), dev.NAMES)
        seen = set()
        for name, operations in dev.NOTES.items():
            self.assertEqual(len(operations), 2)
            for notes in operations:
                self.assertEqual(len(notes), 2)
                for text in notes:
                    with self.subTest(name=name, text=text):
                        self.assertIsInstance(text, str)
                        self.assertTrue(5 <= len(text.split()) <= 13)
                        self.assertNotRegex(text, r"\b(?:A|B)\b")
                        self.assertNotRegex(
                            text.lower(),
                            r"\b(first|second|order|stage|strict|permissive)\b",
                        )
                        self.assertNotIn(text.casefold(), seen)
                        seen.add(text.casefold())
        self.assertEqual(len(seen), 64)

    def test_real_operations_and_counterbalancing(self):
        for name in dev.NAMES:
            source = legacy if name in legacy.NAMES else fresh
            messages = set()
            for marker, index in product(MARKERS, (0, 1)):
                with self.subTest(name=name, marker=marker, index=index):
                    with self.assertRaises((*source.ERRORS, TypeError)) as raised:
                        _operation(name, marker, index)
                    exc = raised.exception
                    raw = str(exc)
                    clean = source.redact(name, raw)
                    self.assertTrue(clean)
                    self.assertNotIn(marker, clean)
                    messages.add((index, clean))
                    for reverse in (False, True):
                        strict = bool(index == int(reverse))
                        expected = (1 if strict else 2, type(exc).__name__, raw, clean)
                        self.assertEqual(
                            dev.run(name, marker, reverse, strict), expected
                        )
                    for note in dev.NOTES[name][index]:
                        self.assertNotIn(marker, note.lower())
                        self.assertNotIn(clean.casefold(), note.casefold())
                        self.assertNotIn(raw.casefold(), note.casefold())
                        self.assertNotIn(type(exc).__name__, note)
            self.assertEqual(len(messages), 2)
            self.assertEqual(len({text for _, text in messages}), 2)
