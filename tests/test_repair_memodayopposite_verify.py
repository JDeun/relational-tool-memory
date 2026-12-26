"""Synthetic frozen decisions, stream positions and paired confidence tests."""

import unittest

import numpy as np
import rtm_repair_memodayopposite_verify as verify


def frozen():
    pairs = np.tile([6, 2], (64, 4, 1))
    scores = np.zeros((64, 9, 4, 8), dtype=np.float32)
    scores[..., 7] = 100
    scores[:, 1, :, 6] = scores[:, 2, :, 2] = 1
    scores[:, 3, :, 2] = scores[:, 4, :, 6] = 1
    native = np.full((64, 9, 4), 2, dtype=np.int64)
    native[:, [1, 4]] = 6
    return pairs, scores, native, native[:, 1:3].copy()


class OppositeTest(unittest.TestCase):
    def test_single_pair_blank_and_reverse_tie(self):
        args = frozen()
        counts = verify.table(*args)
        np.testing.assert_array_equal(counts[0, :, 0], [4, 0, 0, 4, 4, 0, 0, 4])
        np.testing.assert_array_equal(counts[1, :, 0], [0, 4, 4, 0, 0, 4, 4, 0])
        np.testing.assert_array_equal(counts[2, :, 0], [0, 4, 0, 4, 0, 4, 0, 4])
        args[1][0, 1:3] = 0
        args[2][0, 1:3] = 2
        with self.assertRaisesRegex(AssertionError, "contrast"):
            verify.table(*args)
        args[3][0] = 2
        np.testing.assert_array_equal(verify.table(*args)[0, 4:, 0], [0, 4, 0, 4])

    def test_positions_and_recovery_boundaries(self):
        tables = np.zeros((2, 3, 8, 64), dtype=np.int8)
        tables[0, 0, 0, 8 * 2 + 3] = 4
        tables[1, 2, 4, 8 * 2 + 3] = 3
        choice = np.zeros((6, 64, 128, 8), dtype=np.int8)
        paired = choice.copy()
        paired[0, :, 2::8, 3] = 1
        source = np.zeros((64, 128, 8), dtype=np.int8)
        # Only stream zero has a transition from 75% to a low error rate.
        blocks = np.tile([3, 2, 1, 0], (64, 1))
        blocks[0] = [1, 3, 0, 2]
        regime = blocks.repeat(32, axis=1)
        choice[4, 0, [63, 64, 71, 72, 87, 88, 95, 96], 1] = 1
        result = verify.replay(tables, choice, paired, source, regime)
        self.assertEqual(result["recoveryN"], 64)
        np.testing.assert_array_equal(result["recovery"][4], [62, 62])
        np.testing.assert_array_equal(result["recovery"][3], [64, 64])
        np.testing.assert_array_equal(result["hits"][0, 0, 0], 0)
        np.testing.assert_array_equal(result["hits"][0, 0, 1:], 64)
        np.testing.assert_array_equal(result["hits"][1, 2, 0], 48)
        self.assertEqual(result["sourceHits"][4, 0], 1016)

    def test_gate_units_order_and_recovery_penalty(self):
        source = np.full((6, 64), 700, dtype=np.int64)
        source[4:] = 711
        hits = np.full((2, 3, 6, 64), 2800, dtype=np.int64)
        hits[:, 0, 4] = 2900
        hits[1, 0, 5] = 2860
        hits[1, 2, 4] = 2860
        recovery = np.full((6, 2), 2400, dtype=np.int64)
        recovery[4, 0] = 2336
        result = verify.comparisons(source, hits, recovery, 3200)
        expected = np.array([44, 100, 40, 56, 56, 100, 100, 100, 40]) / 4096
        np.testing.assert_array_equal(result["delta"], expected)
        np.testing.assert_array_equal(
            result["ci"], np.repeat(expected[:, None], 2, axis=1)
        )
        self.assertTrue(result["sourcePass"])
        np.testing.assert_array_equal(result["allocationPass"], [True, False])
        np.testing.assert_array_equal(result["unique"], [True, False])
        recovery[4, 0] -= 1
        self.assertFalse(verify.comparisons(source, hits, recovery, 3200)["sourcePass"])

    def test_rate_increase_alone_is_insufficient(self):
        hits = np.zeros((2, 3, 6, 64), dtype=np.int64)
        source = np.zeros((6, 64), dtype=np.int64)
        source[4, 0] = 700
        result = verify.comparisons(source, hits, np.zeros((6, 2), dtype=np.int64), 64)
        self.assertGreater(result["delta"][0], 0.01)
        self.assertEqual(result["ci"][0, 0], 0)
        self.assertFalse(result["sourcePass"])


if __name__ == "__main__":
    unittest.main()
