"""Tiny integer-enumeration checks of R8136 conditional excess losses."""

import math
import unittest
from itertools import product

import numpy as np
from rtm_repair_memooriginbound_replay import replay


def _factor(orientation, flag, error):
    return ((15, 1) if flag == orientation else (9, 7))[error]


def _reference(counts):
    # All 256 independent tuples carry one unit of prior mass. Each of
    # the two shared tuples carries 128. Accumulate exact integer evidence.
    evidence = [[0, 0], [0, 0]]
    for pattern in product((0, 1), repeat=8):
        value = math.prod(
            _factor(orientation, i // 2, i % 2) ** int(count)
            for orientation, row in zip(pattern, counts, strict=True)
            for i, count in enumerate(row)
        )
        evidence[0][pattern[0]] += value
        if min(pattern) == max(pattern):
            evidence[1][pattern[0]] += 128 * value
    total = sum(map(sum, evidence))
    beliefs = [sum(evidence[1]) / total] + [row[1] / sum(row) for row in evidence]
    loss = [[], []]
    for f, g, y, z in product((0, 1), repeat=4):
        rows = []
        for branch in evidence:
            row = []
            for a, b in product((0, 1), repeat=2):
                mass = (3 ** (2 - a - b)) * sum(
                    prior * _factor(u, f, y ^ a) * _factor(u, g, z ^ b)
                    for u, prior in enumerate(branch)
                )
                row.append(mass)
            rows.append(row)
        pooled = [x + y for x, y in zip(*rows, strict=True)]
        for i, row in enumerate(rows):
            for x, y in zip(row, pooled, strict=True):
                ratio = (x * sum(pooled)) / (y * sum(row))
                # Uniform flags, state prior and two report denominators.
                loss[i].append(2 * x / (4 * 16**3 * total) * math.log(ratio))
    return beliefs, list(map(math.fsum, loss))


class OriginBoundReplay(unittest.TestCase):
    def test_all_events_against_exact_enumeration(self):
        rng = np.random.default_rng(241)
        counts = np.stack([rng.multinomial(n, [0.25] * 4, size=8) for n in (4, 8, 16)])
        beliefs, risks = replay(counts)
        for i, group in enumerate(counts):
            expected, regret = _reference(group)
            np.testing.assert_allclose(beliefs[i], expected, rtol=0, atol=1e-13)
            np.testing.assert_allclose(risks[i], regret, rtol=0, atol=1e-13)
        self.assertTrue((risks >= 0).all())
        self.assertTrue((risks <= 2 / math.e).all())

    def test_no_evidence_and_indistinguishable_forecasts(self):
        counts = np.ones((2, 8, 4), dtype=np.uint8)
        counts[1, 0] = [3, 1, 0, 0]
        beliefs, risks = replay(counts)
        np.testing.assert_allclose(beliefs[0], 0.5)
        np.testing.assert_allclose(beliefs[1, 0], 0.5)
        self.assertAlmostEqual(beliefs[1, 1], beliefs[1, 2])
        np.testing.assert_allclose(risks, 0, atol=1e-15)

    def test_inverting_both_flags_relabels_orientations(self):
        counts = np.zeros((2, 8, 4), dtype=int)
        counts[:, :, 0] = 16
        counts[1, :4] = [0, 0, 16, 0]
        beliefs, risks = replay(counts)
        swapped, other = replay(counts[..., [2, 3, 0, 1]])
        np.testing.assert_allclose(swapped[:, 0], beliefs[:, 0])
        np.testing.assert_allclose(swapped[:, 1:], 1 - beliefs[:, 1:], atol=1e-14)
        np.testing.assert_allclose(risks, other, atol=1e-14)

    def test_invalid_counts(self):
        counts = np.ones((1, 8, 4), dtype=int)
        for bad in (-counts, counts[:, 1:], counts.astype(float)):
            with self.assertRaises(ValueError):
                replay(bad)
