"""Sign and exclusion tests for the paired diagnostic."""

import unittest

import numpy as np
import rtm_age_audit_interaction as m


class ContrastTests(unittest.TestCase):
    def test_no_extra_effect(self):
        p = np.array([[0.75, 0.5]])
        q = 1 - p
        y = np.array([[1, 0]])
        r = m.contrasts(y, q, p, q, p)
        np.testing.assert_array_equal(r["difference"], 0)
        np.testing.assert_array_equal(r["directAudit"], [[0.5, 0]])
        r = m.contrasts(y, q, q, q, p)
        np.testing.assert_array_equal(r["difference"], [[0.5, 0]])

    def test_exclude_others(self):
        v = np.arange(5.0)[:, None]
        report = m.overlap({"a": v, "b": -v})
        self.assertEqual(report["a"]["common"]["b"], 1)
        self.assertEqual(report["a"]["withoutTop"], {"a": 0.5, "b": 3.5})
