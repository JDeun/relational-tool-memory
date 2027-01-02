"""Synthetic paired-source interventions with bilingual duplicates."""

import unittest

import numpy as np
from rtm_repair_memodaydory_revise import (
    decisions,
    replacements,
    risks,
    stress,
    verify,
    verify_fit,
)


class Revisions(unittest.TestCase):
    def setUp(self):
        self.kind = np.tile([0, 0, 1, 1], 3)
        self.g = np.repeat([9, 3, 5], 4)
        self.y = np.tile(
            [[True, False], [True, False], [False, False], [False, False]], (3, 1)
        )
        gen = np.random.default_rng(1721)
        self.x = (gen.normal(size=(12, 14)), gen.normal(size=(12, 2, 9)))
        self.q = (gen.normal(size=(4, 14)), gen.normal(size=(4, 2, 9)))
        self.f = gen.normal(size=(2, 4, 2)).astype(np.float32)

    def test_untouched(self):
        for _, mask, options, original in replacements(self.y, self.g, self.kind):
            self.assertEqual(original, 1)
            for opt in options:
                np.testing.assert_equal(opt[~mask], self.y[~mask])
                np.testing.assert_equal(opt[mask][::2], opt[mask][1::2])
        y = self.y.copy()
        y[1] = ~y[1]
        with self.assertRaises(ValueError):
            list(replacements(y, self.g, self.kind))

    def test_complete_cross_check(self):
        args = self.x, self.q, self.y, self.g, self.kind
        z, o, manifest = stress(*args)
        self.assertTrue(verify_fit(*args, z, o))
        self.assertEqual(manifest[1::17].tolist(), [[3, -1], [5, -1], [9, -1]])
        s, _, b, _ = decisions(z, o)
        self.assertTrue(
            verify(z, o, s, np.where(s[None], b[0], self.f[:, None] > 0), self.f)
        )
        for i in range(3, 52, 17):
            np.testing.assert_equal(z[i], z[0])
            np.testing.assert_equal(o[i], o[0])

    def test_switch_and_threshold(self):
        z = np.array([[-0.3, -0.7], [-0.3, -0.1]])
        o = np.array([[[0.3, -0.1], [0.4, -0.1]], [[0.4, 0.6], [0.4, -0.15]]])
        stop, active, b, t = decisions(z, o)
        np.testing.assert_equal(stop[:, 1, 1], [1, 0, 1])
        np.testing.assert_equal(stop[:, 0, 1], [1, 1, 1])
        count = risks(active, b, t, np.array([1]), t[0])
        self.assertEqual(count["anySourceChange"], 1)
        self.assertEqual(count["anyAbstention"], 1)
        self.assertEqual(count["unchangedDecision"], 1)

    def test_reverse_source_and_relation(self):
        z = np.array([[-0.3], [0.3]])
        o = np.array([[[0.3, -0.1]], [[-0.3, -0.1]]])
        s, _, _, _ = decisions(z, o)
        np.testing.assert_equal(s[:, 0, 1], [1, 1, 0])
        np.testing.assert_equal(s[:, 0, 0], [1, 0, 0])
        z[0] = np.inf
        with self.assertRaises(ValueError):
            decisions(z, o)
