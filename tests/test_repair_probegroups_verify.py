"""Synthetic histograms, role-dependent target laws and direct votes."""

import unittest
from itertools import combinations

import numpy as np
import rtm_repair_probegroups_verify as audit


def compositions(g):
    n = 64 // g
    bars = np.array(list(combinations(range(n + g), g)))
    bins = np.diff(bars, axis=1, prepend=-1, append=n + g) - 1
    return np.pad(bins, ((0, 0), (0, 64 - g)))


class ProbeGroupsVerify(unittest.TestCase):
    def test_half_credit_and_constant_actions(self):
        pairs = np.array(
            [[0.0, 0.0], [-0.5, 0.5], [1e-12, 1e-12], [-2e-12, 2e-12], [1.0, 0.0]]
        )
        post = np.array([[0.0, 0.5], [0.5, 0.5], [1.0, 0.5]])
        mass = np.tile([0.25, 0.25, 0.5], (4, 1)).T
        actual = audit.brute(pairs, post, mass)
        for w in range(4):
            np.testing.assert_array_equal(actual[0, w], [0, 0.25, 0, 0.25, 0.5])
            np.testing.assert_array_equal(actual[1, w], [0, 0, 0, 0, 1])

    def test_independent_and_shared_records(self):
        cells, den = audit.group(2)
        for row, p in zip(
            cells, [8 / 49, 116 / 1225, 0.4 * 8 / 49 + 0.6 * 2 / 7], strict=False
        ):
            self.assertAlmostEqual(row[2] / den, p)
        self.assertEqual(2 * cells[3][2], cells[1][2] + cells[2][2])
        mass, post = audit.histograms(1, compositions(1))
        np.testing.assert_array_equal(post, np.full_like(post, 0.5))
        self.assertTrue((mass == mass[:, 0, None]).all())

    def test_all_group_sizes_and_requested_roles(self):
        blocks = [compositions(g) for g in audit.SIZES]
        size = np.repeat(audit.SIZES, [len(x) for x in blocks])
        side = np.arange(64) % 2
        # Under A the delivered positive response makes each target equal to
        # its observation. B, D and E have the opposite target channel.
        mu = np.array([[[-1, 1], [1, -1]], [[1, -1], [-1, 1]], [[1, -1], [-1, 1]]])
        ends = np.zeros((2, 6, 2, 1024))
        for i, (ticket, order, d, _, _) in enumerate(np.ndindex(64, 2, 2, 2, 2)):
            decision = (2 * d - 1) * (1 if order == side[ticket] else -1)
            ends[:, 0, :, i] = decision
            ends[:, 1, :, i] = [-0.5 * decision, 0.5 * decision]
        mass, post, select, rate = audit.evaluate(
            size, np.concatenate(blocks), ends, mu, side
        )
        self.assertEqual(len(mass), 23812)
        self.assertEqual(rate.size, 43008)
        np.testing.assert_allclose(select[0], 0.5, atol=1e-14, rtol=0)
        for i, g in enumerate(audit.SIZES):
            idx = size == g
            np.testing.assert_allclose(mass[idx].sum(0), 1.0, atol=1e-13, rtol=0)
            a, b, d, _ = mass[idx].T
            np.testing.assert_allclose(post[idx, 0], b / (a + b), rtol=0, atol=1e-14)
            np.testing.assert_allclose(
                post[idx, 1], (b + d) / (2 * a + b + d), rtol=0, atol=1e-14
            )
            for rule, world in np.ndindex(2, 4):
                p = select[i, rule, world]
                hit = (5 if world == 0 else 2) / 7
                np.testing.assert_allclose(
                    rate[:, 0, i, rule, world], hit, rtol=0, atol=1e-13
                )
                np.testing.assert_allclose(
                    rate[:, 1, i, rule, world],
                    p * hit + (1 - p) * (1 - hit),
                    rtol=0,
                    atol=1e-13,
                )
        np.testing.assert_array_equal(rate[:, 2:], np.full_like(rate[:, 2:], 0.5))

    def test_repeated_or_invalid_histogram(self):
        cells = compositions(4)
        cells[0] = cells[1]
        with self.assertRaises(ValueError):
            audit.histograms(4, cells)
        cells = compositions(4)
        cells[-1, 8] = 1
        with self.assertRaises(ValueError):
            audit.histograms(4, cells)
