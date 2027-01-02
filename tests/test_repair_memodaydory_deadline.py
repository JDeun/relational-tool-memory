"""Synthetic deadline and memory eligibility checks."""

import unittest

import numpy as np
import rtm_repair_memodaydory_deadline as d

MODES = ("open", "peak", "extra", "both", "both105")


def arrays(*rows):
    return tuple(np.array(x, np.int64) for x in rows)


def expected(single, deficit):
    return {
        "eligible": [row[0] for row in single],
        "deficit": deficit,
        "single": single,
    }


class Deadline(unittest.TestCase):
    def test_switching_envelope_beats_candidate_but_no_one_path_does(self):
        # Candidate has 2,2,8 at t=1,3,4. Direct curves are 4,4,4 and
        # 1,8,8. Each loses at a different deadline, their envelope never does.
        inputs = arrays(
            [[2, 6], [4, 0], [1, 7]],
            [[1, 4], [1, 4], [1, 3]],
            [[10, 10]] * 3,
            [[1, 1]] * 3,
        )
        section = expected([[2, 6, 1, 6, 1], [1, 2, 4, 2, 4]], [[6, 0], [6, 0]])
        self.assertEqual(d.panel(*inputs, 0, (2, 1)), {key: section for key in MODES})

    def test_simultaneous_finishes_and_independent_global_caps(self):
        # Arms 0 and 1 both reach eight at t=7, with differently grouped
        # batches. Arm 2 reaches seven at t=7 and nine at t=8.
        inputs = arrays(
            [[5, 0, 3], [1, 4, 3], [2, 7, 0]],
            [[7, 11, 7], [7, 7, 7], [8, 7, 9]],
            [[15, 10, 6], [5, 16, 5], [12, 8, 14]],
            [[2, 9, 3], [2, 7, 0], [10, 6, 1]],
        )
        tie = [1, 0, 0, 0, 0]
        cross = [2, 1, 1, 1, 1]
        self.assertEqual(
            d.panel(*inputs, 0, (1, 2)),
            {
                "open": expected([tie, cross], [[1, 0], [1, 0]]),
                "peak": expected([cross], [[1, 1], [1, 1]]),
                "extra": expected([tie], [[0, 0], [0, 0]]),
                "both": expected([], None),
                "both105": expected([], None),
            },
        )

    def test_large_integer_allowances_in_both_directions(self):
        # Every entry fits int64, while multiplying by 20 or 21 does not.
        # At this scale converting to a float would discard +/-1 distinctions.
        scale = 2**53
        high, low = 20 * scale, 10 * scale
        inputs = arrays(
            [[8]] * 5,
            [
                [420 * scale],
                [400 * scale],
                [400 * scale - 1],
                [441 * scale],
                [441 * scale + 1],
            ],
            [[20 * high], [21 * high], [21 * high + 1], [20 * high], [20 * high]],
            [[20 * low], [21 * low], [20 * low], [21 * low + 1], [20 * low]],
        )
        fast = [1, 8, 0, 0, 0]
        faster = [2, 8, 0, 8, 0]
        slow = [3, 0, 8, 0, 0]
        slower = [4, 0, 8, 0, 8]
        self.assertEqual(
            d.panel(*inputs, 0, (2, 4, 1, 3)),
            {
                "open": expected([faster, slower, fast, slow], [[8, 0], [8, 0]]),
                "peak": expected([slower, slow], [[0, 8], [0, 0]]),
                "extra": expected([faster, slower], [[8, 0], [8, 0]]),
                "both": expected([slower], [[0, 8], [0, 8]]),
                "both105": expected([slower, fast], [[8, 0], [0, 0]]),
            },
        )

    def test_zero_hits_and_zero_extra(self):
        inputs = arrays([[0], [0]], [[1], [2]], [[4], [4]], [[0], [0]])
        section = expected([[0, 0, 0, 0, 0]], [[0, 0], [0, 0]])
        self.assertEqual(d.panel(*inputs, 1, (0,)), {key: section for key in MODES})

    def test_only_selected_paths_and_candidate_can_be_nonzero_index(self):
        inputs = arrays([[2], [6], [8]], [[2], [1], [1]], [[1]] * 3, [[1]] * 3)
        # Arm 2 must not enter the envelope. The initial zero gives a
        # deficit of zero even though arm 1 leads at every completion.
        section = expected([[0, 0, 6, 0, 6]], [[0, 6], [0, 6]])
        self.assertEqual(d.panel(*inputs, 1, (0,)), {key: section for key in MODES})

    def test_invalid_indices(self):
        inputs = arrays(*([[1], [1], [1]],) * 4)
        for candidate, direct in (
            (-1, (0,)),
            (3, (0,)),
            (1, ()),
            (0, (2, 1, 2)),
            (1, (0, 1)),
            (0, (-1,)),
            (0, (3,)),
            (1.0, (2,)),
            (1, (0.0,)),
            (True, (0,)),
            (1, (False,)),
        ):
            with (
                self.subTest(candidate=candidate, direct=direct),
                self.assertRaises(ValueError),
            ):
                d.panel(*inputs, candidate, direct)

    def test_invalid_shapes_and_types(self):
        for shape in ((1, 3), (2, 0), (2,), (2, 2, 1)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                d.panel(*(np.ones(shape, np.int64) for _ in range(4)), 0, (1,))
        valid = np.ones((3, 2), np.int64)
        for index in range(4):
            for bad in (
                valid[:2],
                valid[:, :1],
                valid.astype(np.int32),
                valid.astype(float),
            ):
                inputs = [valid] * 4
                inputs[index] = bad
                with (
                    self.subTest(index=index, shape=bad.shape, dtype=bad.dtype),
                    self.assertRaises(ValueError),
                ):
                    d.panel(*inputs, 0, (1, 2))

    def test_invalid_values(self):
        for index, value in ((0, -1), (0, 9), (1, 0), (2, 0), (3, -1), (3, 2)):
            inputs = [np.ones((3, 2), np.int64) for _ in range(4)]
            inputs[index][2, 1] = value
            with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                d.panel(*inputs, 0, (1, 2))
