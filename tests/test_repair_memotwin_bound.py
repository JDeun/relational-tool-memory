"""Exhaust the 64 one-cell corruptions and reject the other 192 bit strings."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_memotwin_bound import audit

RULES = np.array(
    [
        list(map(int, bits))
        for bits in (
            "11110000",
            "00001111",
            "11001100",
            "00110011",
            "10101010",
            "01010101",
            "01100110",
            "10011001",
        )
    ]
)


def _observations():
    y = RULES.repeat(8, axis=0)
    y[np.arange(64), np.arange(64) % 8] ^= 1
    return y


def _recoverable(candidates, first, plan):
    transcripts = {(r[first], r[plan[r[first]]]) for r in candidates}
    return len(transcripts)


class TwinBoundsTest(unittest.TestCase):
    def test_all_possible_sources_and_minimal_questions(self):
        y = _observations()
        self.assertEqual(len(set(map(tuple, y))), 64)
        z = audit(y)
        np.testing.assert_array_equal(z["near"], np.arange(8).repeat(8))
        self.assertEqual(z["support"].dtype, bool)
        self.assertEqual(z["follow"].shape, (64, 2))
        for i, observed in enumerate(y):
            distances = [
                sum(a != b for a, b in zip(observed, r, strict=True)) for r in RULES
            ]
            expected = [d in (1, 3) for d in distances]
            self.assertEqual(distances.count(3), 3)
            np.testing.assert_array_equal(z["support"][i], expected)
            candidates = RULES[expected]
            first = next(j for j in range(8) if sum(candidates[:, j]) == 2)
            self.assertEqual(z["choice"][i], first)
            for bit in (0, 1):
                a, b = candidates[candidates[:, first] == bit]
                second = next(j for j in range(8) if a[j] != b[j])
                self.assertEqual(z["follow"][i, bit], second)
                self.assertNotEqual(first, second)

    def test_exhaustive_adaptive_transcripts(self):
        z = audit(_observations())
        self.assertEqual(z["ceilings"].dtype, np.float64)
        for i, mask in enumerate(z["support"]):
            candidates = RULES[mask]
            first = z["choice"][i]
            choices = [j for j in range(8) if j != first]

            # A transcript can identify at most one original rule. Enumerate
            # all 49 adaptive follow-up plans for the chosen first question.
            best = max(
                _recoverable(candidates, first, plan)
                for plan in product(choices, repeat=2)
            )
            self.assertEqual(best, _recoverable(candidates, first, z["follow"][i]))
            one = len(set(candidates[:, first]))
            np.testing.assert_array_equal(
                z["ceilings"][i], np.array([1, one, best]) / len(candidates)
            )
        np.testing.assert_array_equal(z["ceilings"], np.tile([0.25, 0.5, 1.0], (64, 1)))

    def test_all_other_binary_tables_are_rejected(self):
        valid = set(map(tuple, _observations()))
        invalid = set(product((0, 1), repeat=8)) - valid
        self.assertEqual(len(invalid), 192)
        for row in invalid:
            with self.assertRaises(ValueError):
                audit(np.array([row]))
        with self.assertRaises(ValueError):
            audit(np.vstack([_observations(), RULES[0]]))

    def test_invalid_inputs_and_order_invariance(self):
        y = _observations()
        for bad in (y[:, :-1], y[0], y.astype(float), y + 1, y - 1):
            with self.assertRaises(ValueError):
                audit(bad)
        ix = np.random.default_rng(8332).integers(64, size=27)
        batch = audit(y[ix].astype(np.uint8))
        for key, values in audit(y).items():
            np.testing.assert_array_equal(batch[key], values[ix])
