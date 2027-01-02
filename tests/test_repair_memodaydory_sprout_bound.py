"""Compare the replay bound with exhaustive choices on synthetic panels."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_memodaydory_sprout_bound import minimum


def _brute(gains, room, required, pooled):
    best = None
    for choice in product(*(range(int(n) + 1) for n in gains.flat)):
        k = sum(choice)
        if k < pooled or (best is not None and k >= best):
            continue
        used = np.asarray(choice).reshape(gains.shape)
        if (used.sum(axis=1) <= room).all() and (
            k - used.sum(axis=0) >= required
        ).all():
            best = k
    return best


class TestSproutBound(unittest.TestCase):
    def test_shared_batch_conflict(self):
        # Each omission is possible alone. Omitting the first scenario needs
        # both first-batch gains in the second, leaving only one outside it.
        gains = np.array([[2, 2, 0, 0], [0, 0, 1, 1]], dtype=np.int64)
        room = np.array([2, 1], dtype=np.int64)
        for second, expected in [(2, None), (1, 3)]:
            required = np.array([3, second, 0, 0], dtype=np.int64)
            self.assertEqual(minimum(gains, room, required, 1), expected)

    def test_extremes(self):
        gains = 2 * np.eye(8, dtype=np.int64)
        room = np.full(8, 2, dtype=np.int64)
        for need, pooled, expected in [
            (0, 0, 0),
            (0, 13, 13),
            (14, 0, 16),
            (0, 17, None),
        ]:
            required = np.full(8, need, dtype=np.int64)
            self.assertEqual(minimum(gains, room, required, pooled), expected)

    def test_exhaustive_seeded(self):
        rng = np.random.default_rng(984101)
        for b, s in product(range(1, 9), repeat=2):
            for _ in range(4):
                slots = rng.integers(b * s, size=9)
                gains = (
                    np.bincount(slots, minlength=b * s).astype(np.int64).reshape(b, s)
                )
                room = rng.integers(0, 5, size=b, dtype=np.int64)
                required = rng.integers(0, 5, size=s, dtype=np.int64)
                pooled = int(rng.integers(0, 7))
                args = gains, room, required, pooled
                with self.subTest(args=args):
                    self.assertEqual(_brute(*args), minimum(*args))
