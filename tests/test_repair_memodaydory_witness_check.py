"""Hand-computed witness routes with no external examples or predictions."""

import unittest

import numpy as np
from rtm_repair_memodaydory_witness_check import verify


def example():
    below = np.nextafter(0.25, 0.0)
    z = np.array(
        [0.25, -0.25, 0.6, -0.6, 0.7, -0.8, 0.7, 0.8, below, -0.8, -below, 0.7]
    )
    probe = np.array(
        [
            [-2, 1],
            [0.5, 2],
            [2, 1],
            [-1, -3],
            [1, -3],
            [1, -3],
            [0, -3],
            [-2, 2],
            [-3, 1],
            [0.4, 3],
            [-1, -3],
            [-3, -0.0],
        ],
        np.float32,
    )
    orient = np.array(
        [
            [-0.25, 0.25],
            [-0.25, -0.5],
            [0.25, -0.25],
            [-0.25, -below],
            [-0.8, -0.8],
            [-0.4, -0.5],
            [0.25, -0.25],
            [-0.5, 0.5],
            [-0.5, 0.5],
            [below, 0.5],
            [-0.5, -0.5],
            [-0.8, 0.9],
        ],
        np.float64,
    )
    # Rows 2, 5 and 6 can pass the orientation test despite a disagreement
    # in the probe signs. Row 1 fails solely on the retained endpoint.
    chosen = np.array(
        [
            [0, 1, 0, 1, 1, 1, 1, -1, -1, 1, -1, 0],
            [0, 1, -1, 1, 1, -1, -1, -1, -1, 1, -1, -1],
            [0, -1, 0, -1, -1, 1, 1, -1, -1, -1, -1, 0],
        ],
        np.int8,
    )
    first = np.ones((12, 2), np.bool_)
    first[[1, 3, 5, 9, 10], 1] = False
    full = np.where(
        np.stack((first, ~first)),
        np.finfo(np.float32).smallest_subnormal,
        np.float32(-0.0),
    )
    retained = first.copy()
    retained[[0, 2, 11]] = [True, False]
    retained[[4, 6]] = [False, True]
    retained[[1, 3, 5, 9]] = [False, False]
    answers = np.where(chosen[..., None] == -1, first, retained)
    pred = np.stack((answers, ~answers))
    yes = np.tile(
        np.array([[True, False], [True, True], [False, False]], np.bool_), (4, 1)
    )
    return [z, orient, probe, full, chosen, pred, yes]


class WitnessCheck(unittest.TestCase):
    def test_exact_thresholds_zero_ties_and_truth(self):
        data = example()
        self.assertIs(verify(*data), True)
        for truth in ((False, False), (False, True), (True, False), (True, True)):
            data[-1][:] = truth
            self.assertTrue(verify(*data))

    def test_anchor_and_confidence(self):
        for i, new in (
            (0, [0.25, -0.25]),
            (1, [0.25, 0.25]),
            (3, [-0.25, -0.25]),
            (4, [0.8, -0.8]),
            (9, [0.25, 0.5]),
        ):
            data = example()
            data[1][i] = new
            with self.subTest(pair=i), self.assertRaisesRegex(ValueError, "route 2"):
                verify(*data)
        data = example()
        data[0][0] = np.nextafter(0.25, 0.0)
        with self.assertRaisesRegex(ValueError, "route 0"):
            verify(*data)

    def test_each_route_and_method(self):
        data = example()
        for index in np.ndindex(data[4].shape):
            old = data[4][index]
            data[4][index] = 0 if old else 1
            with (
                self.subTest(route=index),
                self.assertRaisesRegex(ValueError, "source"),
            ):
                verify(*data)
            data[4][index] = old
        for index in np.ndindex(data[5].shape):
            data[5][index] ^= True
            with (
                self.subTest(prediction=index),
                self.assertRaisesRegex(ValueError, "answers"),
            ):
                verify(*data)
            data[5][index] ^= True

    def test_malformed_inputs(self):
        for i, value in enumerate(example()):
            for bad in (None, value.tolist(), value[:-1], value.astype(np.int32)):
                data = example()
                data[i] = bad
                with self.subTest(index=i), self.assertRaises(ValueError):
                    verify(*data)
        for i in range(4):
            for bad in (np.nan, np.inf, -np.inf):
                data = example()
                data[i].flat[-1] = bad
                with self.assertRaises(ValueError):
                    verify(*data)
        z, orient, probe, full, chosen, pred, yes = example()
        with self.assertRaises(ValueError):
            verify(
                z[:0],
                orient[:0],
                probe[:0],
                full[:, :0],
                chosen[:, :0],
                pred[:, :, :0],
                yes[:0],
            )
