"""Immediate audit timing on constructed receipts, without a simulation seed."""

import unittest

import numpy as np
import rtm_repair_memoquotaaudit_filter as delayed
from rtm_repair_memoquotanow_filter import infer
from test_repair_memoquotaaudit_filter import audits


class CurrentAudit(unittest.TestCase):
    def test_first_observation_and_one_unaudited_block(self):
        out = infer(audits([(1,), (0,)]))
        np.testing.assert_array_equal(out["shared"], 0.5)
        np.testing.assert_array_equal(
            out["posterior"][:, 0], [[7 / 8, 11 / 16], [1 / 8, 5 / 16]]
        )
        np.testing.assert_array_equal(
            out["posterior"][:, 1], [[50 / 64, 41 / 64], [14 / 64, 23 / 64]]
        )
        np.testing.assert_array_equal(
            out["choices"][:, 0],
            [
                [[1, 0, 1, 1, 1, 1], [1, 0, 0, 1, 1, 1]],
                [[1, 0, -1, -1, -1, -1], [1, 0, 0, -1, -1, -1]],
            ],
        )

    def test_conflicting_local_receipts(self):
        out = infer(audits([(1, 0)]))
        # The second miss has likelihood 37/128 for shared and 1/2 for
        # independent chains. Their updated normal probabilities are
        # (25/74, 25/74) and (25/32, 1/8), respectively.
        self.assertAlmostEqual(out["shared"][0, 1], 37 / 101)
        np.testing.assert_allclose(
            out["posterior"][0, 1], [125 / 202, 41 / 202], rtol=0, atol=1e-14
        )
        np.testing.assert_array_equal(
            out["choices"][0, 1], [[1, 0, 1, -1, 1, 0], [1, 0, -1, -1, -1, -1]]
        )

    def test_last_block_and_margins(self):
        a = audits([(1, 0, 1, 0, 1) * 3, (0, 1, 0, 1, 0) * 3])
        prior = delayed.infer(a)
        now = infer(a)
        self.assertEqual(now["choices"].shape, (2, 16, 2, 6))
        for name, values in now.items():
            np.testing.assert_array_equal(values[:, -1], prior[name][:, -1])
        np.testing.assert_array_equal(now["shared"][:, :-1], prior["shared"][:, 1:])
        np.testing.assert_array_equal(
            now["choices"][:, :-1, :, :4], prior["choices"][:, 1:, :, :4]
        )
        np.testing.assert_allclose(
            now["posterior"][:, -1],
            1 / 8 + 3 / 4 * now["posterior"][:, -2],
            rtol=0,
            atol=1e-14,
        )
        for column, margin in ((4, 0), (5, 1 / 8)):
            p = now["posterior"]
            np.testing.assert_array_equal(
                now["choices"][..., column],
                (p > 0.5 + margin + 1e-12).astype(int)
                - (p < 0.5 - margin - 1e-12).astype(int),
            )

    def test_current_but_no_future_access(self):
        a = audits([(0, 1, 0, 1, 1), (1, 0, 1, 0, 0)])
        original = a.copy()
        now = infer(a)
        np.testing.assert_array_equal(a, original)
        for tick in range(a.shape[1]):
            changed = a.copy()
            changed[0, tick, 4] ^= 1
            other = infer(changed)
            prefix = infer(a[:, : tick + 1])
            for name, values in now.items():
                np.testing.assert_array_equal(values[:, :tick], other[name][:, :tick])
                np.testing.assert_array_equal(values[1], other[name][1])
                np.testing.assert_array_equal(
                    values[:, : tick + 1], prefix[name][:, :-1]
                )
            self.assertNotEqual(
                now["posterior"][0, tick, tick % 2],
                other["posterior"][0, tick, tick % 2],
            )

    def test_no_receipts_and_bad_transport(self):
        empty = np.empty((2, 0, 5), int)
        for name, values in delayed.infer(empty).items():
            np.testing.assert_array_equal(infer(empty)[name], values)
        broken = audits([(1, 0)])
        broken[0, 1, 0] = 0
        with self.assertRaises(ValueError):
            infer(broken)
