import unittest
from unittest.mock import patch

import numpy as np
import rtm_failure_log_fresh as m


class FreshFailureLogs(unittest.TestCase):
    def test_new_diagnostics(self):
        data = m.collect()
        self.assertEqual(data.shape, (8, 2, 2, 2, 8))
        self.assertEqual(data.dtype.kind, "U")
        self.assertEqual(tuple(data[:, 0, 0, 0, 0]), m.NAMES)
        self.assertEqual(tuple(data[0, :, 0, 0, 1]), ("birch", "buttercup"))
        self.assertFalse(
            set(m.NAMES)
            & {"json", "ini", "base64", "utf8", "toml", "csv", "hex", "ascii"}
        )
        self.assertEqual(len(set(data[..., -1].flat)), 16)
        self.assertFalse(set(data[:4, ..., -1].flat) & set(data[4:, ..., -1].flat))
        np.testing.assert_array_equal(data[:, :, 0, :, 5:], data[:, :, 1, ::-1, 5:])
        for i, name in enumerate(m.NAMES):
            for marker in ("birch", "buttercup", "sequoia", "x"):
                # Execute both checks independently of the permissive wrapper.
                for j, op in enumerate(m.operations(name, marker)):
                    with self.assertRaises(m.ERRORS) as caught:
                        op()
                    raw = str(caught.exception)
                    for reverse in (False, True):
                        strict = j == int(reverse)
                        stage, klass, text, cleaned = m.run(
                            name, marker, reverse, strict
                        )
                        self.assertEqual(stage, 1 if strict else 2)
                        self.assertEqual(klass, type(caught.exception).__name__)
                        self.assertEqual(text, raw)
                        self.assertEqual(cleaned, m.redact(name, raw))
                        self.assertEqual(
                            cleaned, data[i, 0, int(reverse), int(strict), -1]
                        )
                        self.assertNotIn(name, cleaned.lower())
                        self.assertNotIn(klass, cleaned)
                        self.assertNotRegex(
                            cleaned,
                            r"(?i)birch|buttercup|sequoia|at position \d|line \d|column \d",
                        )

    def test_execution_order(self):
        called = []

        original = m.operations

        def trace(index):
            called.append(index)
            return original("xml", "sequoia")[index]()

        for reverse in (False, True):
            for strict in (False, True):
                called.clear()
                # Use the actual operations and record when control reaches each.
                with patch.object(
                    m, "operations", return_value=(lambda: trace(0), lambda: trace(1))
                ):
                    m.run("xml", "sequoia", reverse, strict)
                expected = [1, 0] if reverse else [0, 1]
                self.assertEqual(called, expected[:1] if strict else expected)

    def test_invalid_records(self):
        data = m.collect()
        for column, value in (
            (0, "other"),
            (4, "1"),
            (5, ""),
            (6, "wrong"),
            (7, "birch"),
        ):
            changed = data.copy()
            changed[0, 0, 0, 0, column] = value
            with self.assertRaises(ValueError):
                m.validate(changed)
        for marker in ("", "Upper", "α", "bad9", "</xml>", "x\n"):
            with self.assertRaises(ValueError):
                m.run("xml", marker, False, True)
        with self.assertRaises(KeyError):
            m.run("unknown", "sequoia", False, True)
