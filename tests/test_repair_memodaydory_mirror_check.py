"""Small exact reflections with hand-specified invariant subspaces."""

import unittest

import numpy as np
from rtm_repair_memodaydory_mirror_check import verify


def example(dtype=np.float64):
    a, b, c, _ = np.eye(4, dtype=dtype)
    # Fixed subspaces are abc, ab and a. In the middle pair b follows
    # from both endpoint directions together with the probe.
    state = np.stack([b, c, a + b, -2 * b, 0 * a, 3 * a])
    step = np.array(
        [
            [1, 2, -4, 8],
            [-3, 2, -1, 1],
            [0, 1, 2, 3],
            [0, -1, -2, -3],
            [0, 0, 0, 0],
            [3, -3, 4, -2],
        ],
        dtype=dtype,
    )
    reflected = np.array(
        [
            [1, 2, -4, -8],
            [-3, 2, -1, -1],
            [0, 1, -2, -3],
            [0, -1, 2, 3],
            [0, 0, 0, 0],
            [3, 3, -4, 2],
        ],
        dtype=dtype,
    )
    return [state, step, a, reflected, np.array([3, 2, 1], np.int64)]


class MirrorCheck(unittest.TestCase):
    def test_ranks_rotation_and_zero_constraints(self):
        for dtype in (np.float32, np.float64):
            values = example(dtype)
            self.assertIs(verify(*values), True)
            rotation = (
                np.array(
                    [
                        [1, 1, 1, 1],
                        [1, -1, 1, -1],
                        [1, 1, -1, -1],
                        [1, -1, -1, 1],
                    ],
                    dtype=dtype,
                )
                / 2
            )
            transformed = [item @ rotation for item in values[:4]]
            self.assertTrue(verify(*transformed, values[4]))
            values[0][-1] = 0
            self.assertTrue(verify(*values))

    def test_independent_row_scales(self):
        for dtype in (np.float32, np.float64):
            state, step, probe, result, rank = example(dtype)
            large = np.finfo(dtype).max / dtype(16)
            small = np.finfo(dtype).tiny
            state[0] *= large
            state[1] *= small
            probe *= small
            for item in (step, result):
                item[0] *= small
                item[1] *= large
            self.assertTrue(verify(state, step, probe, result, rank))
            result[0, 3] *= -1
            with self.assertRaises(ValueError):
                verify(state, step, probe, result, rank)

    def test_nonreflection_and_wrong_basis(self):
        state, step, probe, result, rank = example()
        # Identity preserves every Gram entry and opposition, but must fail.
        with self.assertRaisesRegex(ValueError, "reflection"):
            verify(state, step, probe, step, rank)
        for i, j in ((0, 2), (1, 1), (5, 0)):
            bad = result.copy()
            bad[i, j] *= -1
            with self.subTest(i=i, j=j), self.assertRaises(ValueError):
                verify(state, step, probe, bad, rank)
        bad = result.copy()
        bad[3, 1] = np.nextafter(bad[3, 1], 0.0)
        with self.assertRaisesRegex(ValueError, "opposite"):
            verify(state, step, probe, bad, rank)
        bad = result.copy()
        bad[4, 0] = np.finfo(float).smallest_subnormal
        with self.assertRaisesRegex(ValueError, "zero step"):
            verify(state, step, probe, bad, rank)

    def test_rank_and_ambiguous_cutoff(self):
        state, step, probe, result, rank = example()
        with self.assertRaisesRegex(ValueError, "rank"):
            verify(state, step, probe, result, rank[::-1])
        state[0] = probe + 1e-12 * state[0]
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            verify(state, step, probe, result, rank)

    def test_malformed(self):
        for i, item in enumerate(example()):
            for bad in (None, item.tolist(), item[:-1], item.astype(np.float32)):
                values = example()
                values[i] = bad
                with self.subTest(i=i), self.assertRaises(ValueError):
                    verify(*values)
        for i in range(4):
            for invalid in (np.nan, np.inf, -np.inf):
                values = example()
                values[i].flat[0] = invalid
                with self.assertRaises(ValueError):
                    verify(*values)
        state, step, probe, result, rank = example()
        with self.assertRaises(ValueError):
            verify(state, step, 0 * probe, result, rank)
        with self.assertRaises(ValueError):
            verify(state[:0], step[:0], probe, result[:0], rank[:0])
        with self.assertRaises(ValueError):
            verify(state[:, :3], step[:, :3], probe[:3], result[:, :3], rank)
