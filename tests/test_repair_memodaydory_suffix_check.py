"""Hand-specified route outcomes for a two-source early-exit audit."""

import unittest

import numpy as np
from rtm_repair_memodaydory_suffix_check import verify


def example():
    below = np.nextafter(0.25, 0.0)
    z = np.array([0.25, -0.25, below, 0.7, 0.8, -1, -below], np.float64)
    probe = np.array(
        [[-2, 1], [-0.5, 4], [8, 1], [-4, 4], [0, -0.25], [0, -0.0], [1, 2]], np.float32
    )
    chosen = np.array(
        [
            [0, 1, -1, -1, 1, -1, -1],
            [1, 0, -1, -1, 0, -1, -1],
            [0, 0, -1, -1, 0, -1, -1],
            [1, 1, -1, -1, 1, -1, -1],
        ],
        np.int8,
    )
    signs = np.array([[1, 1], [1, 0], [0, 1], [1, 1], [0, 0], [0, 1], [1, 0]], np.bool_)
    full = np.where(
        np.stack((signs, ~signs)),
        np.finfo(np.float32).smallest_subnormal,
        np.float32(-0.0),
    )
    first = np.tile(signs, (4, 1, 1))
    first[:, 0] = [[1, 0], [0, 1], [1, 0], [0, 1]]
    first[:, 1] = [[0, 0], [1, 1], [1, 1], [0, 0]]
    first[:, 4] = [[1, 0], [0, 1], [0, 1], [1, 0]]
    pred = np.stack((first, ~first))
    yes = np.array([[1, 0], [0, 0], [0, 1], [1, 1], [1, 1], [0, 1], [1, 0]], np.bool_)
    return [z, probe, full, chosen, pred, yes]


class SuffixCheck(unittest.TestCase):
    def test_ties_thresholds_and_all_truth_pairs(self):
        data = example()
        self.assertIs(verify(*data), True)
        # Changing the labels must leave every routing choice unchanged.
        for answer in ((False, False), (False, True), (True, False), (True, True)):
            data[-1][:] = answer
            self.assertTrue(verify(*data))

    def test_wrong_routes_including_fixed_and_skipped(self):
        for r, i in np.ndindex(4, 7):
            data = example()
            data[3][r, i] = 1 if data[3][r, i] != 1 else 0
            with (
                self.subTest(route=r, pair=i),
                self.assertRaisesRegex(ValueError, "source"),
            ):
                verify(*data)
        data = example()
        data[3][0, 0] = -2
        with self.assertRaises(ValueError):
            verify(*data)

    def test_mutated_retained_omitted_and_unskipped_answers(self):
        for i in np.ndindex(2, 4, 7, 2):
            data = example()
            data[4][i] = not data[4][i]
            with (
                self.subTest(index=i),
                self.assertRaisesRegex(ValueError, "predictions"),
            ):
                verify(*data)
        data = example()
        data[0][0] *= -1
        with self.assertRaises(ValueError):
            verify(*data)

    def test_bad_shapes_dtypes_and_nonfinite(self):
        for i, value in enumerate(example()):
            for bad in (None, value.tolist(), value[:-1], value.astype(np.int32)):
                data = example()
                data[i] = bad
                with self.subTest(index=i), self.assertRaises(ValueError):
                    verify(*data)
        for i in range(3):
            for bad in (np.nan, np.inf, -np.inf):
                data = example()
                data[i].flat[-1] = bad
                with self.assertRaises(ValueError):
                    verify(*data)
        z, probe, full, chosen, pred, yes = example()
        with self.assertRaises(ValueError):
            verify(
                z[:0], probe[:0], full[:, :0], chosen[:, :0], pred[:, :, :0], yes[:0]
            )
