"""Analytic fixtures for conditional eight-probe trajectory tallies."""

import json
import unittest
from fractions import Fraction as F
from itertools import product

import numpy as np
from rtm_repair_memodaydory_epochproof import verify


def _fixture():
    signs, bits = (-1, 1), (0, 1)
    events = np.array(list(product(bits, bits, signs, signs, range(7))), np.int64)
    high, _, x, y, k = events.T
    decisions = np.stack(
        (np.ones_like(x), x, y, np.where(high, y, 1), np.where(k == 6, 1, -1))
    )
    grid = product(signs, signs, (0,), signs, range(3), range(3), (0, 1, 4), range(8))
    rows = np.array(list(grid), np.int64)
    old, b, _, desired, _, _, _, angle = rows.T
    zero = np.zeros_like(old)
    scores = np.array(
        [
            [old, b],
            [desired, b],
            [-desired, b],
            [zero, zero],
            [desired, np.where(angle == 0, b, -b)],
            [-desired, -b],
        ],
        np.float64,
    ).transpose(0, 2, 1)
    return {"rows": rows, "events": events, "decision": decisions, "scores": scores}


def _analytic():
    denominator = 32 * 16**6
    counts = np.empty((3, 2, 5, 6, 3), np.int64)
    old = F(3, 4)
    high, low = F(15, 16), F(10, 16)
    mean = (high + low) / 2
    all_six = (high**6 + low**6) / 2
    for i, p in enumerate((high, mean, low)):
        for reset in (0, 1):
            # Two independent state draws have agreement probability 5/8.
            first = (5 * mean + 3 * (1 - mean)) / 8 if reset else mean
            rates = (old, first, mean, (p + old) / 2, F(1, 4) + all_six / 2)
            for j, a in enumerate(rates):
                outcomes = [
                    (old, 1, old),
                    (a, 1, a),
                    (1 - a, 1, 1 - a),
                    (F(1, 2), F(1, 2), F(1, 4)),
                    (a, F(1, 8), a / 8),
                    (1 - a, 0, 0),
                ]
                for arm, metrics in enumerate(outcomes):
                    for m, rate in enumerate(metrics):
                        counts[i, reset, j, arm, m] = int(rate * denominator)
    return counts, denominator


class EpochProof(unittest.TestCase):
    def test_exact_closed_form_and_denominator(self):
        raw = _fixture()
        counts, denominator = _analytic()
        result = json.loads(json.dumps(verify(raw, counts, denominator)))
        self.assertTrue(result["reproduced"])
        self.assertEqual(result["cells"], 540)
        scale = result["conditionalDenominator"] // denominator
        self.assertEqual(verify(raw, counts * scale, denominator * scale), result)

    def test_one_unit_tamper_and_layout(self):
        raw = _fixture()
        counts, denominator = _analytic()
        for value in (0, denominator + 1, float(denominator)):
            with self.assertRaises(ValueError):
                verify(raw, counts, value)
        for wrong in (counts.astype(float), counts[:, ::-1], counts[..., 1:]):
            with self.assertRaises(ValueError):
                verify(raw, wrong, denominator)
        counts[2, 1, 4, 5, 2] += 1
        with self.assertRaisesRegex(ValueError, "trajectory audit"):
            verify(raw, counts, denominator)

    def test_incomplete_or_changed_prediction(self):
        counts, denominator = _analytic()
        for name in ("rows", "events", "decision", "scores"):
            with self.subTest(name=name):
                raw = _fixture()
                raw[name].flat[-1] *= -1
                with self.assertRaises(ValueError):
                    verify(raw, counts, denominator)
