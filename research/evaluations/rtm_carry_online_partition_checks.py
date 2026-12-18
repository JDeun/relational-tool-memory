"""R2083. Onset partitions must respect equivalence and time order."""

import unittest

import numpy as np
import torch
from rtm_carry_online_compact import compact


class OnsetPartitions(unittest.TestCase):
    def test_permutation_and_single_group(self):
        rng = np.random.default_rng(2083)
        rows = [
            (*torch.from_numpy(rng.random((2, 5, 16)) / 20), 1 + t % 3, 0)
            for t in range(64)
        ]
        args = (
            np.ones(5) / 5,
            rng.dirichlet(np.ones(5)),
            rows,
            np.arange(64),
            rng.uniform(0, 0.08, (63, 2)),
        )
        slots = rng.integers(3, size=64)
        read = rng.integers(2, size=64)
        single, _ = compact(args, slots, read)
        pooled, _ = compact(args, slots, read, buckets=4, assign=lambda t: 1)
        np.testing.assert_allclose(single, pooled, atol=1e-10, rtol=0)
        for partition in (lambda t: t // 16, lambda t: t % 4):
            p, n = compact(args, slots, read, buckets=4, assign=partition)

            def shuffled(t, partition=partition):
                return (2, 0, 3, 1)[partition(t)]

            q, m = compact(args, slots, read, buckets=4, assign=shuffled)
            self.assertEqual(n, m)
            np.testing.assert_allclose(p, q, atol=1e-10, rtol=0)
            self.assertGreater(np.max(np.abs(p - single)), 1e-9)
            altered = read.copy()
            altered[29:] ^= 1
            r, _ = compact(args, slots, altered, buckets=4, assign=partition)
            np.testing.assert_array_equal(p[:, :29], r[:, :29])
