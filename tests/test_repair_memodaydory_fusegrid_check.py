"""Tiny exact families with hand-computed mask and certificate expectations."""

import unittest

import numpy as np
from rtm_repair_memodaydory_fusegrid_check import verify, witness


def example():
    return np.array([[1, -1]], np.float32), {
        "plain": (0, 1, 3),
        "mean": (0, 3),
        "shrink": (0, 1),
        "joint": (0, 1, 3),
    }


class FuseGridCheck(unittest.TestCase):
    def test_single_pair_and_reversal(self):
        scores, families = example()
        self.assertIs(verify(scores, families), True)
        for mask in range(4):
            self.assertEqual(witness(scores, mask), (0, 1) if mask == 2 else ())
        reversed_masks = {
            "plain": (0, 2, 3),
            "mean": (0, 3),
            "shrink": (0, 2),
            "joint": (0, 2, 3),
        }
        self.assertTrue(verify(scores[:, ::-1], reversed_masks))

    def test_closed_tie_and_fixed_endpoints(self):
        # At exactly t=1/2 both crossing lines are zero. Only bit 3 is
        # positive there in the zero-offset family.
        scores = np.array([[1, -3], [-1, 3]], np.float32)
        self.assertTrue(
            verify(
                scores,
                {
                    "plain": (0, 8, 9, 13, 15),
                    "mean": (0, 12, 15),
                    "shrink": (8, 9, 12),
                    "joint": (0, 8, 9, 12, 13, 15),
                },
            )
        )
        # For these two pairs the last score is zero only at t=1.
        scores = np.array([[1, -1], [2, 0]], np.float32)
        self.assertTrue(
            verify(
                scores,
                {
                    "plain": (0, 4, 5, 13, 15),
                    "mean": (0, 12, 15),
                    "shrink": (5, 12, 13),
                    "joint": (0, 4, 5, 12, 13, 15),
                },
            )
        )

    def test_exact_narrow_interval(self):
        # Even the difference of the two means disappears in binary64.
        maximum = np.finfo(np.float32).max
        tiny = np.finfo(np.float32).smallest_subnormal
        scores = np.array([[maximum, tiny], [maximum, 0]], np.float32)
        self.assertTrue(
            verify(
                scores,
                {
                    "plain": (0, 5, 7, 15),
                    "mean": (0, 3, 15),
                    "shrink": (7, 15),
                    "joint": (0, 1, 3, 5, 7, 15),
                },
            )
        )
        self.assertEqual(witness(scores, 3), ())

    def test_three_sign_certificate_and_lexicographic_ties(self):
        # Making line 0 positive and lines 2 and 4 negative requires both
        # t < 1/2 and t > 1/2. Line 1 would give another certificate.
        scores = np.array([[0, 0], [1, -3], [-1, 3]], np.float32)
        self.assertEqual(witness(scores, 0b100011), (0, 2, 4))
        self.assertEqual(witness(scores, 0b100000), ())
        self.assertEqual(witness(scores, 0b100001), (0, 1))
        # A later contradictory pair takes priority over an earlier triple.
        extended = np.vstack((scores, scores[:1]))
        self.assertEqual(witness(extended, 0b00100011), (0, 6))

    def test_eight_tied_pairs(self):
        scores = np.zeros((8, 2), np.float32)
        scores[:, 1] = -0.0
        pair = (0, 65535)
        self.assertTrue(
            verify(scores, {"plain": pair, "mean": pair, "joint": pair, "shrink": (0,)})
        )
        self.assertEqual(witness(scores, 1 << 15), (0, 15))

    def test_malformed_or_incomplete(self):
        scores, families = example()
        for bad in (
            None,
            scores.tolist(),
            scores[:, 0],
            scores[:0],
            scores[:, :1],
            scores.astype(float),
            np.tile(scores, (9, 1)),
            scores * np.nan,
            scores * np.inf,
        ):
            with self.assertRaises(ValueError):
                verify(bad, families)
            with self.assertRaises(ValueError):
                witness(bad, 0)
        for bad in (False, np.int64(1), -1, 4, 1.0, None):
            with self.assertRaises(ValueError):
                witness(scores, bad)
        for bad in (
            None,
            [0, 1, 3],
            (0, True, 3),
            (0, np.int64(1), 3),
            (0, 1, 1, 3),
            (0, 3, 1),
            (0, 3),
            (0, 1, 2, 3),
        ):
            with self.assertRaises(ValueError):
                verify(scores, {**families, "joint": bad})
        for bad in (None, {}, {**families, "other": ()}):
            with self.assertRaises(ValueError):
                verify(scores, bad)
