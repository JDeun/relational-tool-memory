"""R3170. Check a full 256-state enumeration and probe what the decision can see."""

import unittest

import numpy as np
import rtm_carry_online_current_second_score as study


class Review(unittest.TestCase):
    def test_tie(self):
        grid = np.zeros((9, 6, 4))
        choices = study.select(grid, grid, np.arange(9) % 4)
        np.testing.assert_array_equal(choices, np.full((4, 9), 5))

    def test_second_information(self):
        rng = np.random.default_rng(317001)
        times = np.array([0, 1, 3, 9, 10, 12, 25, 41])
        size = 1 << np.searchsorted(times, np.arange(64), side="right")
        raw = np.stack([rng.normal(size=size.sum()), rng.random(size.sum())])
        start = size.cumsum() - size
        received = rng.integers(0, 256, 9)
        flips = rng.integers(0, 256, 9)
        first = rng.integers(0, 4, (2, 9))

        def run(r, f):
            base = np.zeros((9, 64))
            one = np.zeros((2, 9, 64))
            for i in range(9):
                err = np.arange(256)
                lookup = start + ((r[i] ^ err[:, None]) % size)
                log, q = raw[:, lookup]
                w = study.panel.WEIGHTS[:, None] * np.exp(log)
                base[i] = (q * w).sum(0) / w.sum(0)
                for t in range(2):
                    k = first[t, i]
                    which = (err >> k) & 1 == (f[i] >> k) & 1
                    v = w * which[:, None]
                    post = (q * v).sum(0) / v.sum(0)
                    one[t, i] = np.where(np.arange(64) >= times[k] + 2, post, base[i])
            return study.panel.row(raw, times, r, f, first, base, one)

        grid, blind, pairs, error = run(received, flips)
        self.assertLess(error, 1e-12)
        for i in range(9):
            for t in range(2):
                k = first[t, i]
                for j in range(6):
                    if k == j:
                        continue
                    for step in (12, 14, 30, 53):
                        err = np.arange(256)
                        log, p = raw[
                            :, start[step] + ((received[i] ^ err) % size[step])
                        ]
                        mass = study.panel.WEIGHTS * np.exp(log)
                        mass *= ((err ^ flips[i]) & (1 << k)) == 0
                        wrong = (err >> j) & 1
                        if step == 12:
                            q = [
                                np.average(p, weights=mass * (wrong == z))
                                for z in (0, 1)
                            ]
                            r = np.average(wrong, weights=mass)
                            expected = [r, *q, r * (1 - r) * (q[1] - q[0]) ** 2]
                            np.testing.assert_allclose(
                                grid[t, i, j], expected, atol=1e-13, rtol=0
                            )
                        else:
                            mass *= ((err ^ flips[i]) & (1 << j)) == 0
                            self.assertAlmostEqual(
                                pairs[t, i, j, step],
                                np.average(p, weights=mass),
                                places=12,
                            )

        # Change an unavailable original reply but keep the delivered record.
        g, v, altered, _ = run(received, flips ^ 32)
        np.testing.assert_array_equal(g, grid)
        np.testing.assert_array_equal(v, blind)
        np.testing.assert_array_equal(altered[:, :, :, :14], pairs[:, :, :, :14])
        np.testing.assert_array_equal(altered[:, :, :5], pairs[:, :, :5])
        self.assertTrue((abs(altered[:, :, 5] - pairs[:, :, 5]) > 1e-6).any())
        # Change a future delivery while preserving all original replies.
        g, v, altered, _ = run(received ^ 64, flips ^ 64)
        np.testing.assert_array_equal(g, grid)
        np.testing.assert_array_equal(v, blind)
        np.testing.assert_array_equal(altered[:, :, :, :25], pairs[:, :, :, :25])


if __name__ == "__main__":
    unittest.main()
