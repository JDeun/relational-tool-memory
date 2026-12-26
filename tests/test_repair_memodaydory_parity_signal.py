"""Check the noisy parity posterior against exact synthetic model averaging."""

import json
import unittest
from fractions import Fraction
from itertools import product
from math import prod

from rtm_repair_memodaydory_parity_signal import infer


def _records(effects):
    return [
        (c, s, bool((c % 2) ^ (s and y))) for c, y in effects.items() for s in (0, 1)
    ]


def _reference(effects, x):
    evidence, numerator = Fraction(0), Fraction(0)
    for coeff in product((0, 1), repeat=4):
        values = []
        for i in range(8):
            bits = (1, i // 4, i // 2 % 2, i % 2)
            values.append(sum(a * b for a, b in zip(coeff, bits, strict=True)) % 2)
        for noise in (Fraction(k, 8) for k in range(5)):
            probabilities = [(1 - noise if b else noise) for b in values]
            mass = (
                prod(
                    probabilities[c] if y else 1 - probabilities[c]
                    for c, y in effects.items()
                )
                / 80
            )
            evidence += mass
            numerator += mass * probabilities[x]
    coin = Fraction(1, 2) ** len(effects)
    return {
        "affine": float(numerator / evidence),
        "support": float(evidence / (coin + evidence)),
        "mixture": float((numerator + coin / 2) / (coin + evidence)),
    }


class ParitySignalTest(unittest.TestCase):
    def test_exact_integration_and_noiseless_fallback(self):
        effects = {0: 0, 1: 1, 2: 1, 3: 0, 4: 0}
        for fit in (True, False):
            effects[3] = int(not fit)
            for x in (5, 6, 7):
                result = infer(_records(effects), x)
                json.dumps(result, allow_nan=False)
                for k, v in _reference(effects, x).items():
                    self.assertEqual(result[k], v)
                self.assertIs(result["fit"], fit)
                self.assertEqual(result["exact"], float(x != 7) if fit else 0.5)

    def test_controls_and_symmetry(self):
        effects = {0: 0, 1: 0, 2: 0, 3: 1, 6: 0}
        rows = _records(effects)
        result = infer(rows, 7)
        self.assertEqual(result["iid"], 0.5)
        self.assertEqual(result["frequency"], 2 / 7)
        self.assertEqual(result["nearest"], 0.5)
        self.assertEqual(result, infer([(c, 1 - s, y) for c, s, y in rows[::-1]], 7))
        complement = infer([(c, s, not y if s else y) for c, s, y in rows], 7)
        for k in ("affine", "mixture", "exact", "frequency", "nearest", "subset"):
            self.assertAlmostEqual(result[k] + complement[k], 1.0)
        self.assertEqual(result["support"], complement["support"])

    def test_reject_malformed_or_leaking_input(self):
        rows = _records(dict.fromkeys(range(5), True))
        for bad, x in (
            (rows, 2),
            (rows, 8),
            (rows[:-1], 7),
            (rows[:-1] + [rows[0]], 7),
            (rows[:-1] + [(6, 1, True)], 7),
            (rows[:-1] + [(4, 1, 1)], 7),
            (rows[:-1] + [(4, 2, True)], 7),
        ):
            with self.assertRaises(ValueError):
                infer(bad, x)
