"""Synthetic policy pairs for the descriptive internal-versus-extracted counts."""

import unittest

import numpy as np
from rtm_repair_memodayanchor_switch import decompose


def _example():
    rows = np.random.default_rng(17).permutation(256).reshape(32, 2, 2, 2)
    a = np.arange(32) % 8
    candidates = np.column_stack((a, (a + 1) % 8))
    target = np.empty((256, 32), dtype=np.int64)
    target[rows] = candidates.T
    prediction = np.broadcast_to(target, (3, 2, 3, 13, 256, 32)).copy()
    return prediction, rows, target, candidates


class AnchorSwitchTest(unittest.TestCase):
    def test_partition_and_outside_disagreement(self):
        prediction, rows, target, candidates = _example()
        # At order 0 the exception and normal days are 0 and 1. Six pairs
        # cover all classes, including an outside pair with exactly one hit.
        pairs = rows.reshape(-1, 2)[:6]
        selected = (2, 1, 0)
        local = prediction[selected]
        local[0, pairs, 0] = [[0, 1], [1, 0], [0, 0], [1, 1], [2, 1], [2, 3]]
        local[4, pairs, 0] = [[1, 0], [0, 1], [0, 1], [1, 0], [1, 1], [0, 1]]
        result = decompose(prediction, rows, target, candidates)
        counts = {
            "fixed": 3,
            "harmed": 5,
            "outside": 3,
            "disagreement": 9,
            "correctBoth": 4091,
            "swappedBoth": 1,
            "alwaysTrust": 1,
            "alwaysIgnore": 1,
            "outsidePair": 2,
        }
        self.assertEqual(set(result), set(counts))
        for k, changed in counts.items():
            expected = np.full((3, 2, 3), 4096 if k == "correctBoth" else 0, np.int64)
            expected[selected] = changed
            np.testing.assert_array_equal(result[k], expected, strict=True)

    def test_one_sided_policy_keeps_half_the_individual_hits(self):
        prediction, rows, target, candidates = _example()
        prediction[..., 0, :, :] = candidates[:, 0]
        prediction[..., 4, :, :] = candidates[:, 1]
        result = decompose(prediction, rows, target, candidates)
        for key in ("fixed", "harmed", "alwaysTrust"):
            np.testing.assert_array_equal(result[key], 4096)
        np.testing.assert_array_equal(result["disagreement"], 8192)
        np.testing.assert_array_equal(result["correctBoth"], 0)

    def test_inconsistent_alignment_and_impossible_extraction(self):
        prediction, rows, target, candidates = _example()
        for invalid in (rows % 255, rows[..., ::-1]):
            with self.assertRaises(ValueError):
                decompose(prediction, invalid, target, candidates)
        with self.assertRaises(ValueError):
            decompose(prediction, rows, target, candidates[:, [1, 1]])
        prediction[0, 1, 2, 4, 0, 0] = 7
        with self.assertRaises(ValueError):
            decompose(prediction, rows, target, candidates)


if __name__ == "__main__":
    unittest.main()
