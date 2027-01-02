"""Synthetic event calculations for R7236 per-ticket reader selection."""

import unittest

import numpy as np
from rtm_repair_writevalue_counts import recount


class WriteValueCounts(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7236)
        self.index = self.rng.permutation(
            np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        )
        self.truth = 1 - 2 * self.index[:, 2]
        self.bank = self.rng.integers(-1, 2, (2, 4, 68, 128), dtype=np.int8)
        self.grid = self.rng.integers(-1, 2, (2, 4, 81, 128), dtype=np.int8)
        self.grid[:, :, 0] = self.bank[:, :, 13]
        self.state = self.rng.integers(0, 4, (17, 4, 2, 2, 2, 16), dtype=np.int8)
        self.mode = self.rng.integers(0, 3, (4, 2, 17, 4, 2, 2, 2, 128), dtype=np.int8)
        self.mass = self.rng.dirichlet(np.ones(17), size=(5, 5))

    def report(self):
        return recount(
            self.index, self.bank, self.grid, self.state, self.mode, self.mass
        )

    def test_all_direct_gains_and_internal_columns(self):
        self.state.fill(2)
        self.mode[:3] = np.arange(3)[:, None, None, None, None, None, None, None]
        static, routed, share = self.report()
        self.assertEqual(static.shape, (8, 2, 149))
        self.assertEqual(routed.shape, (8, 4, 2, 82))
        self.assertEqual(share.shape, (4, 2, 3))
        votes = np.concatenate((self.bank[:, 2], self.grid[:, 2]), axis=1)
        hits = np.where(votes == 0, 0.5, votes == self.truth)
        for g in range(8):
            expected = hits[..., self.index[:, 0] == g].mean(-1)
            np.testing.assert_allclose(static[g], expected, rtol=0, atol=1e-13)
            for m in range(3):
                refs = [(13, 45, 46)[m]] + [
                    68 + (0, j - j % 9, j)[m] for j in range(81)
                ]
                np.testing.assert_allclose(
                    routed[g, m], expected[:, refs], rtol=0, atol=1e-13
                )
                np.testing.assert_allclose(
                    share[m], np.tile(np.eye(3)[m], (2, 1)), rtol=0, atol=1e-13
                )

    def test_event_enumeration_per_individual_ticket(self):
        self.mass[0].fill(0)
        for j, k in enumerate((16, 1, 12, 5, 0)):
            self.mass[0, j, k] = 1
        static, routed, share = self.report()
        expected_static = np.zeros((128, 2))
        expected_routed = np.zeros((128, 4, 2, 4))
        expected_share = np.zeros_like(share)
        slots = 2 * self.index[:, 0] + self.index[:, 1]
        rows = np.arange(128)
        for j, w, v, b, t in np.ndindex(5, 4, 2, 2, 2):
            c = j / 4
            probability = (
                (0.7, 0.1, 0.1, 0.1)[w]
                / 10
                * (0.8, 0.2)[b]
                * (c * (b == t) + (1 - c) * (0.8, 0.2)[t])
            )
            k = (16, 1, 12, 5, 0)[j]
            f = self.state[k, w, v, b, t, slots]
            votes = self.bank[:, f, 34, rows].T
            expected_static += probability * np.where(
                votes == 0, 0.5, votes == self.truth[:, None]
            )
            for p, m in np.ndindex(4, 2):
                branch = self.mode[p, m, k, w, v, b, t]
                expected_share[p, m] += (
                    probability * np.bincount(branch, minlength=3) / 128
                )
                for i, r in enumerate((0, 1, 24, 81)):
                    if r == 0:
                        votes = self.bank[m, f, np.array([13, 45, 46])[branch], rows]
                    else:
                        y = r - 1
                        votes = self.grid[
                            m, f, np.array([0, y - y % 9, y])[branch], rows
                        ]
                    expected_routed[:, p, m, i] += probability * np.where(
                        votes == 0, 0.5, votes == self.truth
                    )
        for g in range(8):
            keep = self.index[:, 0] == g
            np.testing.assert_allclose(
                static[g, :, 34], expected_static[keep].mean(0), atol=1e-13, rtol=0
            )
            np.testing.assert_allclose(
                routed[g][..., [0, 1, 24, 81]],
                expected_routed[keep].mean(0),
                atol=1e-13,
                rtol=0,
            )
        np.testing.assert_allclose(share, expected_share, atol=1e-13, rtol=0)

    def test_other_priors_do_not_contribute(self):
        before = self.report()
        self.mass[1:] = self.mass[1:, ..., ::-1]
        for x, y in zip(before, self.report(), strict=True):
            np.testing.assert_array_equal(x, y)

    def test_invalid_inputs(self):
        self.grid[0, 0, 0, 0] = 1 if self.bank[0, 0, 13, 0] != 1 else -1
        with self.assertRaisesRegex(ValueError, "bypass"):
            self.report()
        self.grid[:, :, 0] = self.bank[:, :, 13]
        for x in (self.mode, self.mass, self.index, self.state, self.bank):
            old = x.flat[0]
            x.flat[0] = 9
            with self.assertRaises(ValueError):
                self.report()
            x.flat[0] = old
