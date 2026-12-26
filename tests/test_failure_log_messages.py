"""Check separation of actual diagnostics, not merely replay of a message label."""

import unittest

import numpy as np
import rtm_failure_log_messages as m


class FailureLogMessages(unittest.TestCase):
    def test_native(self):
        rows = m.collect()
        text, bits = m.validate(rows)
        self.assertEqual(len(rows), 32)
        self.assertEqual(len(set(text.flat)), 16)
        np.testing.assert_array_equal(bits, np.tile([0, 1], (8, 2, 1)))
        for name, mark, enabled, stage, klass, raw, msg in rows:
            self.assertNotIn(mark, msg)
            self.assertNotIn(klass, msg)
            self.assertNotIn(name, msg.lower())
            self.assertNotRegex(
                msg, r"(?i)line [0-9]|position [0-9]|hexadecimal|base64|\\x01"
            )
            self.assertEqual(msg, m.redact(name, raw))
            self.assertEqual(stage, 2 - int(enabled))

    def test_counterfeit(self):
        rows = m.collect()
        for value in ("", "poppy", "json", rows[1][-1]):
            invalid = rows.copy()
            invalid[0] = (*invalid[0][:-1], value)
            with self.assertRaises((ValueError, AssertionError)):
                m.validate(invalid)
