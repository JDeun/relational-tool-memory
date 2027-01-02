"""Exhaustive checks of the R8362 question geometry and two-rule bound."""

import unittest
from itertools import permutations, product

import numpy as np
from rtm_repair_memostillprobe_bound import analyze

_RULES = np.unpackbits(
    np.array([15, 240, 51, 204, 85, 170, 102, 153], np.uint8)[:, None],
    axis=1,
    bitorder="little",
)


def _histories():
    rows = _RULES.repeat(8, axis=0)
    rows[np.arange(64), np.arange(64) % 8] ^= 1
    return rows


class ProbeBoundTest(unittest.TestCase):
    def test_every_history_and_both_first_replies(self):
        histories = _histories()
        self.assertEqual(len(set(map(tuple, histories))), 64)
        result = analyze(histories)
        self.assertEqual(result["support"].dtype, bool)
        self.assertEqual(result["agree"].dtype, bool)
        self.assertEqual(result["probes"].shape, (64, 2, 3))
        for i, y in enumerate(histories):
            support = [sum(r != y) in (1, 3) for r in _RULES]
            np.testing.assert_array_equal(result["support"][i], support)
            question = next(j for j in range(8) if sum(_RULES[support, j]) == 2)
            self.assertEqual(result["choice"][i], question)
            for bit in (0, 1):
                allowed = _RULES[:, question] == bit
                np.testing.assert_array_equal(result["agree"][i, bit], allowed)
                first, second = np.flatnonzero(allowed & support)
                third, fourth = np.flatnonzero(allowed & np.logical_not(support))
                audits, splits = [], []
                for state in range(8):
                    a, b, c, d = _RULES[[first, second, third, fourth], state]
                    if a == b and c == d and a != c:
                        audits.append(state)
                    if a != b and c != d:
                        splits.append(state)
                self.assertEqual((len(audits), len(splits)), (1, 2))
                self.assertNotIn(question, audits + splits)
                np.testing.assert_array_equal(result["probes"][i, bit], audits + splits)

    def test_complement_invariance(self):
        histories = _histories()
        original = analyze(histories)
        inverted = analyze(1 - histories)
        for key in ("choice", "agree", "probes"):
            np.testing.assert_array_equal(original[key], inverted[key])
        np.testing.assert_array_equal(~original["support"], inverted["support"])

    def test_all_1536_ordered_top_pairs_attain_the_bound(self):
        result = analyze(_histories())
        tested = 0
        for i, reply in np.ndindex(64, 2):
            possible = np.flatnonzero(result["agree"][i, reply])
            audit, split, _ = result["probes"][i, reply]
            for first, second in permutations(possible, 2):
                opposing = result["support"][i, first] != result["support"][i, second]
                probe = audit if opposing else split
                self.assertNotEqual(_RULES[first, probe], _RULES[second, probe])
                # A positive prior with the nominated leading pair. Enumerate
                # the best final guess after each answer to every question.
                mass = np.zeros(8, int)
                mass[possible] = 1
                mass[first], mass[second] = 5, 3
                best_yes = (mass[:, None] * _RULES).max(axis=0)
                best_no = (mass[:, None] * (1 - _RULES)).max(axis=0)
                gains = best_yes + best_no
                self.assertEqual(gains[probe], 8)
                self.assertEqual(gains.max(), 8)
                tested += 1
        self.assertEqual(tested, 1536)

    def test_invalid_observations_and_mixed_batch(self):
        histories = _histories()
        invalid = set(product((0, 1), repeat=8)) - set(map(tuple, histories))
        for bad in invalid:
            with self.assertRaises(ValueError):
                analyze(np.array([bad]))
        for bad in (
            histories[0],
            histories[:, :7],
            histories.astype(float),
            histories + 1,
            np.vstack([histories, _RULES[0]]),
        ):
            with self.assertRaises(ValueError):
                analyze(bad)
