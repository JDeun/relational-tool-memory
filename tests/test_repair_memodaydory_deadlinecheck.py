"""Synthetic tests for integer deadline deficits and changing resource envelopes."""

import json
import unittest
from copy import deepcopy
from itertools import product

import numpy as np
from rtm_repair_memodaydory_deadlinecheck import check_grid, check_panel


class DeadlineGrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pairs = list(product((19, 20, 21), (0, 1, 2)))
        profiles = np.array(list(product(pairs, repeat=3)), dtype=np.int64)
        ticks, hits = profiles.transpose(2, 0, 1)
        total = hits.sum(1)
        first = (hits * (ticks == 19)).sum(1)
        middle = total - (hits * (ticks == 21)).sum(1)
        # Of the three deadlines only t=20 gains one tick of slack.
        common = np.maximum(
            0, np.maximum(first - first[:, None], total - total[:, None])
        )
        strict = np.maximum(common, middle - middle[:, None])
        relaxed = np.maximum(common, middle - total[:, None])
        cls.raw = {"ticks": ticks, "hits": hits, "gap": np.stack([strict, relaxed])}

    def test_all_ordered_pairs(self):
        result = json.loads(json.dumps(check_grid(self.raw)))
        self.assertIs(result["reproduced"], True)
        for bins, expected in zip(result["histograms"], self.raw["gap"], strict=True):
            self.assertEqual(sum(bins), 729**2)
            self.assertEqual(
                bins, [int(np.count_nonzero(expected == i)) for i in range(7)]
            )

    def test_corrupt_profile_or_deficit(self):
        for key, pos in (
            ("ticks", (0, 0)),
            ("hits", (670, 1)),
            ("gap", (0, 6, 200)),
            ("gap", (1, 728, 728)),
        ):
            changed = self.raw[key].copy()
            changed[pos] += 1
            with self.subTest(key=key, pos=pos), self.assertRaises(ValueError):
                check_grid({**self.raw, key: changed})
        with self.assertRaises(ValueError):
            check_grid({**self.raw, "unknown": True})
        for key, array in self.raw.items():
            for bad in (array.astype(np.int32), array[:-1], None):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    check_grid({**self.raw, key: bad})


def panel():
    # The fastest route changes over time. Neither of the two early leaders
    # keeps up with the candidate at 60 ticks or the late specialist at 62.
    hits = np.array([[7, 0, 0], [0, 5, 4], [4, 1, 3], [3, 1, 1], [6, 0, 0]], np.int64)
    ns = np.array(
        [[19, 40, 80], [20, 38, 62], [21, 40, 60], [21, 40, 60], [20, 40, 70]], np.int64
    )
    peak = np.array(
        [[1, 106, 80], [2, 105, 80], [4, 100, 85], [2, 90, 20], [20, 100, 40]], np.int64
    )
    extra = np.array(
        [[0, 0, 22], [1, 0, 20], [4, 0, 20], [0, 0, 15], [0, 0, 21]], np.int64
    )
    rows = {
        4: [4, 6, 2, 2, 2],
        1: [1, 1, 4, 1, 4],
        3: [3, 0, 3, 0, 3],
        0: [0, 7, 1, 7, 1],
    }

    def group(indices, strict, relaxed):
        return {
            "eligible": indices,
            "deficit": [strict, relaxed],
            "single": [rows[i].copy() for i in indices],
        }

    return [hits, ns, peak, extra, 2, (4, 1, 3, 0)], {
        "open": group([4, 1, 3, 0], [7, 1], [7, 0]),
        "peak": group([4, 3], [6, 2], [2, 2]),
        "extra": group([1, 3], [1, 3], [1, 1]),
        "both": group([3], [0, 3], [0, 3]),
        "both105": group([4, 1, 3], [6, 2], [2, 0]),
    }


class DeadlinePanel(unittest.TestCase):
    def test_switching_envelope_and_integer_boundaries(self):
        args, expected = panel()
        self.assertIs(check_panel(*args, expected), True)
        # All stored counters fit int64 but their scaled products do not.
        for index in (1, 2, 3):
            args[index] *= 2**56
        self.assertIs(check_panel(*args, expected), True)
        args[1][2, 0] += 1
        with self.assertRaises(ValueError):
            check_panel(*args, expected)

    def test_simultaneous_events_and_empty_sets(self):
        hits = np.array([[3, 4], [5, 3]], np.int64)
        times = np.array([[10, 10], [10, 10]], np.int64)
        peak = np.array([[7, 8], [9, 9]], np.int64)
        extra = np.array([[0, 0], [0, 1]], np.int64)
        expected = {
            name: {"eligible": [], "single": [], "deficit": None}
            for name in ("peak", "extra", "both", "both105")
        }
        expected["open"] = {
            "eligible": [1],
            "single": [[1, 1, 0, 1, 0]],
            "deficit": [[1, 0], [1, 0]],
        }
        self.assertIs(check_panel(hits, times, peak, extra, 0, [1], expected), True)
        expected["peak"]["deficit"] = [[0, 0], [0, 0]]
        with self.assertRaises(ValueError):
            check_panel(hits, times, peak, extra, 0, [1], expected)

    def test_one_batch_zero_hits(self):
        zeros = np.zeros((2, 1), dtype=np.int64)
        ones = np.ones_like(zeros)
        expected = {
            name: {
                "eligible": [0],
                "single": [[0, 0, 0, 0, 0]],
                "deficit": [[0, 0], [0, 0]],
            }
            for name in ("open", "peak", "extra", "both", "both105")
        }
        self.assertIs(check_panel(zeros, ones, ones, zeros, 1, [0], expected), True)

    def test_bad_inputs(self):
        args, expected = panel()
        for index, errors in enumerate(((-1, 9), (0, -1), (0, -1), (-1, 2))):
            value = args[index]
            for bad in (value[:-1], value.astype(np.int32), None):
                with self.subTest(index=index), self.assertRaises(ValueError):
                    check_panel(*args[:index], bad, *args[index + 1 :], expected)
            for invalid in errors:
                bad = value.copy()
                bad[0, 0] = invalid
                with (
                    self.subTest(index=index, invalid=invalid),
                    self.assertRaises(ValueError),
                ):
                    check_panel(*args[:index], bad, *args[index + 1 :], expected)
        for c, d in (
            (0, []),
            (2, [2]),
            (2, [1, 1]),
            (0, [5]),
            (-1, [1]),
            (True, [0]),
            (0, [True]),
            (1, None),
            (0, [1.0]),
        ):
            with self.subTest(candidate=c, direct=d), self.assertRaises(ValueError):
                check_panel(*args[:4], c, d, expected)
        for shape in ((2, 0), (1, 1), (2,), (2, 1, 1)):
            ones = np.ones(shape, dtype=np.int64)
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                check_panel(ones, ones, ones, ones, 0, [1], expected)

    def test_bad_report(self):
        args, expected = panel()
        for name in expected:
            for key in expected[name]:
                bad = deepcopy(expected)
                bad[name][key] = None
                with self.subTest(name=name, key=key), self.assertRaises(ValueError):
                    check_panel(*args, bad)
        for bad in ({}, None, {**expected, "other": True}):
            with self.assertRaises(ValueError):
                check_panel(*args, bad)
        for invalid in (True, 1.0, 0):
            bad = deepcopy(expected)
            bad["open"]["deficit"][0][1] = invalid
            with self.assertRaises(ValueError):
                check_panel(*args, bad)
        expected["open"]["eligible"].reverse()
        with self.assertRaises(ValueError):
            check_panel(*args, expected)
