"""Verify independent per-span extrema against explicit endpoint enumeration."""

import unittest
from itertools import product

import numpy as np
import rtm_carry_range as trial
import rtm_carry_state_checks as dense


class RangeChecks(unittest.TestCase):
    def test_enumeration(self):
        *_, row, s = dense.inputs(5, 10)
        none, paths, p = trial.review.spans(row)
        parts = trial.study.prepare_spans(none, paths)
        signals = trial.review.policy(p, s)[0][:, 0]
        limits, free = trial.limits(parts, signals)
        base, (times, starts, ends, first, second, diffs) = parts
        for m, v in enumerate(signals):
            expected = np.stack([base, base], -1)
            for t, i, j, a, b, diff in zip(
                times, starts, ends, first, second, diffs, strict=True
            ):
                d = v[t, 0, i : j + 1] - v[t, 1, i : j + 1]
                z = np.array(list(product([0.0, 1.0], repeat=len(d)))) @ d
                shift = ((a + b) * a * np.exp(z) / (a * np.exp(z) + b) - a) * diff
                expected[t] += [shift.min(), shift.max()]
            np.testing.assert_allclose(limits[m], expected, rtol=0, atol=1e-12)
        zero = np.zeros_like(signals)
        fixed, again = trial.limits(parts, zero)
        np.testing.assert_array_equal(free, again)
        np.testing.assert_allclose(
            fixed, np.broadcast_to(base[None, :, None], fixed.shape), rtol=0, atol=1e-12
        )

    def test_causality(self):
        *_, row, s = dense.inputs(7, 12)

        def compute(inputs):
            none, paths, p = trial.review.spans(inputs)
            v = trial.review.policy(p, s)[0][:, 0]
            return trial.limits(trial.study.prepare_spans(none, paths), v)

        limits, free = compute(row)
        alt = tuple(v.copy() for v in row)
        alt[-1][6:] *= 0.2
        s[:, 6:, 2] += 2
        after, loose = compute(alt)
        np.testing.assert_array_equal(limits[:, :6], after[:, :6])
        np.testing.assert_array_equal(free[:6], loose[:6])
