"""Break-even checks for a cold alternate branch and reused policy tables."""

import unittest

import numpy as np
import rtm_repair_memodayspanfee_measure as m
from rtm_repair_memodayspanfee_score import amortize, grade
from rtm_repair_memodayspanfee_verify import verify


class FeeTest(unittest.TestCase):
    def test_amortization(self):
        np.testing.assert_array_equal(
            amortize(np.array([4.0, 5.0, 9.0, 9.0]), np.array([2.0, 2.0, 0.0, -0.1])),
            [2, 3, -1, -1],
        )
        with self.assertRaises(ValueError):
            amortize(np.array([np.inf]), np.array([0.2]))

    def test_complete_rotations(self):
        order = m.schedule().reshape(4, 6, 6)
        for block in order:
            for axis in (0, 1):
                np.testing.assert_array_equal(
                    np.sort(block, axis=axis),
                    np.broadcast_to(np.arange(6), (6, 6)).swapaxes(0, 1)
                    if axis == 0
                    else np.broadcast_to(np.arange(6), (6, 6)),
                )

    def test_trace(self):
        p, public, sql, metrics = (
            m.span.read(9210),
            m.cap.read(9213),
            m.cap.read(9214),
            m.cap.read(9215),
        )
        raw = m.read(9217)
        score = grade(raw, p, public, sql, metrics)
        self.assertTrue(verify(p, public, sql, metrics, raw, score)["steady"])
        score["count"][0, 0] += 1
        with self.assertRaises((ValueError, AssertionError)):
            verify(p, public, sql, metrics, raw, score)
        raw["bounds"][1, 1, 0] += 1
        changed = grade(raw, p, public, sql, metrics)
        self.assertFalse(changed["steady"])
        self.assertFalse(changed["passed"].any())

    def test_192_is_inclusive(self):
        raw = m.read(9217)
        sql = {"build": np.zeros((64, 5), int)}
        metrics = {"passed": np.ones(2, bool), "primary": np.ones((5, 6))}
        metrics["primary"][1, 2] = 2
        for n in (192, 193):
            raw["wall"][:] = 1000 * n
            s = grade(raw, m.span.read(9210), m.cap.read(9213), sql, metrics)
            np.testing.assert_array_equal(s["passed"], [n <= 192] * 2)
            np.testing.assert_array_equal(s["count"][:, 1], [-1, -1])
