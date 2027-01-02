"""Deterministic checks with fixed, externally supplied histories."""

import math
import unittest
from itertools import accumulate

from rtm_change_direct import Direct, _glr, _upper, _xlogx


def divergence(p, q):
    a = p * math.log(p / q) if p else 0
    b = (1 - p) * math.log((1 - p) / (1 - q)) if p < 1 else 0
    return a + b


class DirectChecks(unittest.TestCase):
    def test_kl_upper_brackets_and_endpoints(self):
        for n, age in ((7, 19), (50, 300), (100, 5000)):
            self.assertEqual(_upper(n, n, age), 1)
            self.assertAlmostEqual(_upper(0, n, age), 1 - age ** (-1 / n))
            for k in range(n):
                q = _upper(k, n, age)
                self.assertGreaterEqual(q, k / n)
                self.assertLessEqual(n * divergence(k / n, q), math.log(age) + 1e-10)
                high = min(1.0, q + (1 - k / n) * 2**-20)
                # For p < 1 the divergence at q = 1 is infinite.
                if high < 1:
                    self.assertGreater(n * divergence(k / n, high), math.log(age))

    def test_glr_matches_direct_kl_grid(self):
        for data in ([0] * 10 + [1] * 10, [1, 0, 0, 1, 1] * 3 + [0] * 5):
            p = sum(data) / len(data)
            expected = max(
                k * divergence(sum(data[:k]) / k, p)
                + (20 - k) * divergence(sum(data[k:]) / (20 - k), p)
                for k in (5, 10, 15)
            )
            self.assertAlmostEqual(
                _glr(list(accumulate(data, initial=0)), _xlogx(20)), expected
            )
        self.assertEqual(_glr([0] * 21, _xlogx(20)), 0)

    def test_restart_scope_and_cadence(self):
        for mode in ("local", "global"):
            p = Direct(mode, 5000)
            p.record(2, 1)
            for reward in [1] * 10 + [0] * 9:
                p.record(1, reward)
            self.assertEqual(p.restarts, 0)
            period = p.period
            p.record(1, 0)
            self.assertEqual(p.restarts, 1)
            self.assertLess(p.period, period)
            self.assertEqual(p.last_reset[1], 21)
            self.assertEqual(p.prefix[1], [0])
            self.assertEqual(p.counts, [0, 0, int(mode == "local")])
            self.assertEqual(p.wins, p.counts)
            self.assertEqual(p.last_reset[2], 0 if mode == "local" else 21)

    def test_sliding_window_counts_global_steps(self):
        full, recent = Direct("all", 300), Direct("window", 300)
        self.assertEqual(recent.width, 42)
        for p in (full, recent):
            p.record(0, 1)
            for _ in range(recent.width):
                p.record(2, 0)
        self.assertEqual(recent.counts, [0, 0, 42])
        self.assertEqual(recent.wins, [0, 0, 0])
        self.assertEqual(full.counts, [1, 0, 42])
        self.assertEqual(full.choose(), 1)
        self.assertEqual(recent.choose(), 0)

    def test_forced_rounds_are_deterministic_after_off_policy_input(self):
        p = Direct("local", 300)
        for _ in range(p.period):
            p.record(2, 0)
        for i in range(3):
            self.assertEqual((p.choose(), p.choose()), (i, i))
            p.record(0, 1)
        self.assertEqual(p.choose(), 1)

    def test_invalid_record_does_not_advance_time(self):
        p = Direct("window", 2)
        for pair in [(-1, 1), (0, 2), (3, 0), (1, 0.5)]:
            with self.assertRaises(ValueError):
                p.record(*pair)
        self.assertEqual(p.t, 0)
        p.record(0, 1)
        p.record(1, 0)
        with self.assertRaises(ValueError):
            p.record(2, 1)
        self.assertEqual(p.t, 2)
