"""Synthetic signed edit logits, case-specific writers and clean target controls."""

import unittest

import numpy as np
from rtm_repair_memodaydefer_reference import _read, _truth


class DeferReferenceTest(unittest.TestCase):
    def test_unchanged_calibration_and_rule_parity(self):
        base = np.tile([2, 4], (32, 1))
        probe = base.copy()
        probe[np.arange(32), np.arange(32) % 2] += 1
        grid = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        clean = {
            "base": base,
            "newProbe": probe,
            "current": base[:, None] + grid,
            "dates": np.tile([6, 7], (32, 1)),
        }
        rule = np.arange(256) % 4
        account = np.arange(256) // 4 % 32
        orders = 4 * account + np.arange(4)[:, None]
        expected = np.empty_like(orders)
        for i, j in np.ndindex(orders.shape):
            first, second = grid[i]
            c, w = (first, second) if account[j] % 2 == 0 else (second, first)
            expected[i, j] = 6 + (c, 1 - c, w, 1 - w)[rule[j]]
        np.testing.assert_array_equal(_truth(clean, orders, rule), expected)

    def test_swap_writer_and_damaged_followup(self):
        swap = np.arange(256) ^ 1
        # Both notices score the carrier sign. The odd row has the larger
        # margin, so the pair resolves to warehouse on even rows.
        logits = np.zeros((1, 256, 4, 2, 8))
        logits[0, :, :, 0, 0] = [1, 1, -1, -1]
        logits[0, 1::2, :, 1, 1] = [2, 2, -2, -2]
        writer = np.eye(8)[(np.arange(8) + 1) % 8]
        raw = {"logits": logits, "values": np.tile(writer, (1, 256, 1, 1))}
        dates = np.tile([2, 5], (4, 256, 1))
        signs = np.repeat(
            np.array([[1, 1], [-1, 1], [1, -1], [-1, 1]])[:, None], 256, axis=1
        )
        role = np.zeros((4, 256))
        role[3] = -1
        out = _read(raw, role, swap, signs, dates)
        expected = np.tile([3, 3, 6, 3], (256, 1)).T
        expected[:, 1::2] = np.array([3, 6, 3, 6])[:, None]
        np.testing.assert_array_equal(out[0], expected)
        np.testing.assert_array_equal(out[1], expected)
        np.testing.assert_array_equal(out[2], np.where(signs[..., 1] > 0, 2, 5))
        np.testing.assert_array_equal(out[3], np.where(signs[..., 0] > 0, 2, 5))
