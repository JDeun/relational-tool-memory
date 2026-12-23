"""Small exhaustive checks of the assignment ceilings."""

import itertools
import unittest

import numpy as np
import rtm_repair_memodaytrustlimit_data as m
from rtm_repair_memodaytrustlimit_score import solve


class TrustLimit(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(9385)
        for _ in range(8):
            ok = rng.integers(0, 2, (1, 2, 2, 5, 1, 3, 2), dtype=np.int8)
            address, tier, both, each = solve(ok)
            for s in (0, 1):
                delta = (ok[0, 0, :, :, 0, :, s] - ok[0, 1, :, :, 0, :, s]).reshape(
                    10, 3
                )
                alt = [sum(row) for row in delta]
                self.assertEqual(tier[0, 1, 0, s], max(alt[5:]))
                self.assertEqual(both[0, 0, s], max(alt))
                self.assertEqual(
                    each[0, 0, s],
                    max(
                        sum(delta[r, k] for k, r in enumerate(picks))
                        for picks in itertools.product(range(10), repeat=3)
                    ),
                )
                np.testing.assert_array_equal(address[0, :, :, 0, s].reshape(10), alt)

    def test_decisions(self):
        d = m.read(9383)
        self.assertFalse((d["protected"] & d["flip"]).any())
        self.assertFalse(d["flip"][:, :, 4].any())
        score = m.read(9384)
        self.assertTrue((np.diff(score["bounds"], axis=-1) >= 0).all())
        self.assertTrue(m.read(9385)["reproduced"])
