"""Hand-checked synthetic panels for the exact two-parameter score sweep."""

import unittest

import numpy as np
from rtm_repair_memodaydory_fusegrid import families


class FuseGrid(unittest.TestCase):
    def test_simultaneous_zero_and_open_intervals(self):
        # At t=1/3 both inner entries vanish. On either side a different
        # one is positive. The shared offset cannot split them at the tie.
        scores = np.array([[2, -1], [1, -2]], dtype=np.float32)
        self.assertEqual(
            families(scores),
            {
                "plain": (0, 1, 5, 7, 15),
                "mean": (0, 3, 15),
                "shrink": (1, 3, 5),
                "joint": (0, 1, 3, 5, 7, 15),
            },
        )

    def test_order_changes_without_crossing_zero(self):
        # Bits 4 and 5 are always tied, even as the other scores cross them.
        scores = np.array([[5, 1], [4, 0], [3, 3]], dtype=np.float32)
        self.assertEqual(
            families(scores),
            {
                "plain": (0, 1, 5, 53, 55, 63),
                "mean": (0, 51, 63),
                "shrink": (55, 63),
                "joint": (0, 1, 5, 49, 51, 53, 55, 63),
            },
        )

    def test_mask_available_only_between_two_interior_cuts(self):
        # Exactly bits 0, 4 and 5 can lead only for 1/4 < t < 1/2.
        scores = np.array([[8, 0], [6, 2], [5, 5], [3, 3]], dtype=np.float32)
        result = families(scores)
        self.assertIn(49, result["joint"])
        for name in ("mean", "plain", "shrink"):
            self.assertNotIn(49, result[name])

    def test_distinct_cuts_closer_than_binary64_resolution(self):
        # The two nontrivial zero crossings both round to 1 in binary64.
        f = np.finfo(np.float32)
        tiny = f.smallest_subnormal
        scores = np.array([[f.max, -tiny], [f.max, -2 * tiny]], dtype=np.float32)
        self.assertEqual(families(scores)["shrink"], (5, 7, 15))

    def test_nonsplittable_ties_and_strides(self):
        scores = np.array([[-1, 1], [1, -1]], dtype=np.float32)[:, ::-1]
        scores.setflags(write=False)
        self.assertEqual(
            families(scores),
            {
                "plain": (0, 9, 15),
                "mean": (0, 15),
                "shrink": (0, 9),
                "joint": (0, 9, 15),
            },
        )
        panel = np.tile(np.array([0.0, -0.0], dtype=np.float32), (8, 1))
        result = families(panel)
        for key in ("plain", "mean", "joint"):
            self.assertEqual(result[key], (0, 65535))
        self.assertEqual(result["shrink"], (0,))
        self.assertTrue(
            all(type(k) is int for values in result.values() for k in values)
        )

    def test_one_pair_and_input_contract(self):
        pair = np.array([[1, -1]], dtype=np.float32)
        self.assertEqual(families(pair)["joint"], (0, 1, 3))
        for bad in (
            None,
            pair.tolist(),
            pair.astype(np.float64),
            np.ma.array(pair),
            pair.ravel(),
            pair.T,
            pair[:0],
            np.tile(pair, (9, 1)),
            pair * np.inf,
            pair * np.nan,
        ):
            with self.assertRaises(ValueError):
                families(bad)
