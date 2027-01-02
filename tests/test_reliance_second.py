"""Historical markers only. No reliance trial, probe, or target is run."""

import unittest

import numpy as np
import rtm_reliance_data as data
import rtm_reliance_second as native


class RelianceSecondTest(unittest.TestCase):
    def test_stages_and_stability(self):
        self.assertEqual(native.MARKERS, ("hazel", "hawthorn"))
        self.assertEqual(tuple(native.NOTES), native.NAMES)
        self.assertEqual(len(native.NAMES), 12)
        for name in native.NAMES:
            reference = None
            for marker in native.MARKERS:
                with self.subTest(name=name, marker=marker):
                    rows = []
                    for op in native.operations(name, marker):
                        with self.assertRaises(native.ERRORS) as error:
                            op()
                        exc = error.exception
                        raw = str(exc)
                        clean = native.redact(name, raw)
                        self.assertTrue(clean.strip())
                        self.assertNotIn(marker, clean)
                        rows.append((type(exc).__name__, raw, clean))
                    self.assertEqual(len(rows), 2)
                    self.assertNotEqual(rows[0][-1], rows[1][-1])
                    stable = [(kind, clean) for kind, _, clean in rows]
                    if reference is not None:
                        self.assertEqual(stable, reference)
                    reference = stable
                    for reverse in (False, True):
                        for strict in (False, True):
                            expected = rows[reverse ^ (not strict)]
                            self.assertEqual(
                                native.run(name, marker, reverse, strict),
                                (2 - int(strict), *expected),
                            )

    def test_disjoint_language(self):
        names, history = data.previous()
        self.assertEqual(len(set(names)), 88)
        self.assertEqual(len(set(names + native.NAMES)), 100)
        self.assertFalse(set(native.NAMES) & set(data.first.NAMES))
        marker = native.MARKERS[0]
        messages = np.array(
            [
                [
                    native.run(name, marker, False, strict)[-1]
                    for strict in (True, False)
                ]
                for name in native.NAMES
            ]
        )
        notes = np.array([native.NOTES[name] for name in native.NAMES])
        self.assertEqual(notes.shape, (12, 2, 2))
        for name, texts, errors in zip(native.NAMES, notes, messages, strict=True):
            for line in texts.flat:
                self.assertTrue(5 <= len(line.split()) <= 13)
                self.assertTrue(line[-1].isalpha())
                self.assertNotIn(name.casefold(), line.casefold().split())
                self.assertNotRegex(
                    line,
                    r"\b(?:first|second|reverse|answer|strict|permissive|stage|A|B)\b",
                )
                for error in errors:
                    self.assertNotIn(error.casefold(), line.casefold())
        for key, current, total in (("messages", messages, 176), ("notes", notes, 352)):
            old = [history[0][key], *(entry[key][16:] for entry in history[1:])]
            previous = {
                s.strip().rstrip(".").casefold() for group in old for s in group.flat
            }
            self.assertEqual(len(previous), total)
            fresh = {s.strip().rstrip(".").casefold() for s in current.flat}
            self.assertEqual(len(previous | fresh), total + current.size)

    def test_invalid_name(self):
        with self.assertRaises(KeyError):
            native.operations("missing", native.MARKERS[0])
