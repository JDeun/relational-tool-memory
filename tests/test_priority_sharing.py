"""Exact synthetic checks for sharing isolated observations across alerted tools."""

import unittest
from itertools import permutations, product

import numpy as np
import rtm_priority_sharing as sharing


def _histories(n):
    # Enumerate n observed tools and one more whose code remains unknown.
    # Each latent event has integer weight in units of 1/400 in its regime.
    words = {w: np.zeros((2, 2, 2), dtype=np.int64) for w in product((0, 1), repeat=n)}
    events = list(product((0, 1), repeat=3))
    for assignment in product(events, repeat=n + 1):
        weight = 1
        for regime, code, order in assignment:
            if code == order:
                break  # An alert requires exactly one change.
            c, o = (9, 1) if regime else (1, 9)
            weight *= (c if code else 20 - c) * (o if order else 20 - o)
        else:
            word = tuple(row[1] for row in assignment[:-1])
            g, bit, _ = assignment[-1]
            words[word][0, g, bit] += weight
            if all(row[0] == g for row in assignment):
                # A shared regime has a single prior draw instead of n + 1.
                words[word][1, g, bit] += weight * 2**n
    return words


class PrioritySharing(unittest.TestCase):
    def test_joint_events_ordered_masses_and_next_code(self):
        for n in range(4):
            histories = _histories(n)
            total = sum(histories.values()).sum(axis=(1, 2))
            # Both hypotheses give the same chance of observing every alert.
            np.testing.assert_array_equal(total, (2 * 182) ** (n + 1))
            accumulated = np.zeros(2)
            for word, counts in histories.items():
                actual = sharing.infer(np.array(word, dtype=np.uint8))
                evidence = counts.sum(axis=(1, 2))
                changed = counts[:, :, 1].sum(axis=1)
                np.testing.assert_allclose(actual["mass"], evidence / total)
                accumulated += actual["mass"]
                self.assertAlmostEqual(actual["common"], evidence[1] / evidence.sum())
                self.assertAlmostEqual(
                    actual["regime"], counts[1, 1].sum() / evidence[1]
                )
                risk = [
                    changed[0] / evidence[0],
                    changed[1] / evidence[1],
                    changed.sum() / evidence.sum(),
                ]
                np.testing.assert_allclose(actual["risk"], risk, rtol=1e-13)
                if n <= 1:
                    self.assertAlmostEqual(actual["common"], 0.5)
            np.testing.assert_allclose(accumulated, 1)

    def test_order_symmetry_retraction_and_restoration(self):
        for word in product((0, 1), repeat=3):
            bits = np.array(word)
            result = sharing.infer(bits)
            mirror = sharing.infer(1 - bits)
            self.assertAlmostEqual(result["common"], mirror["common"])
            np.testing.assert_allclose(result["mass"], mirror["mass"])
            np.testing.assert_allclose(result["risk"], 1 - mirror["risk"])
            self.assertAlmostEqual(result["regime"], 1 - mirror["regime"])
            for perm in set(permutations(word)):
                other = sharing.infer(np.array(perm))
                for key in ("mass", "common", "regime", "risk"):
                    np.testing.assert_allclose(other[key], result[key])
            for i in range(3):
                reduced = np.delete(bits, i)
                withdrawn = sharing.infer(reduced)
                if reduced[0] == reduced[1]:
                    self.assertGreater(withdrawn["common"], 0.5)
                else:
                    self.assertLess(withdrawn["common"], 0.5)
                    np.testing.assert_allclose(withdrawn["risk"], 0.5)
                restored = sharing.infer(np.append(reduced, bits[i]))
                for key in ("mass", "common", "regime", "risk"):
                    np.testing.assert_allclose(restored[key], result[key])

    def test_invalid_observations(self):
        for bad in (1, [[0, 1]], [1] * 4, [2], [-1], [0.25], [0, np.nan]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sharing.infer(np.asarray(bad))

    def test_each_alert_pattern_rank_and_ties(self):
        grid = np.array(list(product((0, 1), repeat=12)), dtype=np.uint8)
        np.random.default_rng(5899).shuffle(grid)
        power = np.array([0, 3, 2, 1, 3, 0, 4, 0.5, 3, 4, 2, 0])
        ranked = [
            sorted(np.flatnonzero(row), key=lambda i: (-power[i], i)) for row in grid
        ]
        previous = np.zeros_like(grid, dtype=bool)
        for cap in range(4):
            expected = np.zeros_like(previous)
            for row, order in enumerate(ranked):
                expected[row, order[:cap]] = True
            actual = sharing.select(power, grid, cap)
            self.assertEqual(actual.dtype, np.bool_)
            np.testing.assert_array_equal(actual, expected)
            self.assertFalse((previous & ~actual).any())
            previous = actual
