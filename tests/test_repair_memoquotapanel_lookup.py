"""Synthetic audit policies across seeds, training orders and decoders."""

import unittest

import numpy as np
from rtm_repair_memoquotapanel_lookup import verify_actions
from test_repair_memoquotaaudit_lookup import fixture


def panel():
    d, y, public, _, _ = fixture()
    rng = np.random.default_rng(361)
    delayed, now = rng.integers(-1, 2, size=(2, 2, 4, 2, 6))
    pred = np.tile(y["pred"], (3, 2, 1, 1, 1, 1))
    pred[..., 1, 0] = public[..., 1].ravel()
    pred[..., 1, 1] = 1 + public[..., 0].ravel()
    off = pred[0, 0, :, :, 1].copy().reshape(2, 2, 4, 8, 2)
    for seed, order in np.ndindex(3, 2):
        for arm in (0, 5, 7):
            a = pred[seed, order, :, :, arm, 1]
            a[:] = 1 + (a - 1 + seed * 2 + order) % 8
    actions = np.empty((3, 2, 2, 2, 4, 8, 4, 2), dtype=np.int8)
    for i, j, k in np.ndindex(2, 4, 8):
        transport = public[i, j, k, 0]
        row = (i * 4 + j) * 8 + k
        for s, (choices, column) in enumerate(
            ((delayed, 5), (now, 5), (now, 2), (now, 4))
        ):
            arm = {-1: 7, 0: 5, 1: 0}[choices[i, j, transport, column]]
            actions[:, :, :, i, j, k, s] = pred[:, :, :, row, arm]
    return d, {**y, "pred": pred}, public, delayed, now, actions, off


class PanelLookup(unittest.TestCase):
    def test_ordering(self):
        d, y, public, delayed, now, actions, off = panel()
        self.assertTrue(verify_actions(d, y, public, delayed, now, actions, off))
        for axis in (0, 1, 2, 6):
            with self.assertRaises(AssertionError):
                verify_actions(d, y, public, delayed, now, np.flip(actions, axis), off)
        with self.assertRaises(AssertionError):
            verify_actions(d, y, public, now, delayed, actions, off)

    def test_frozen_arms_and_off(self):
        args = panel()
        d, y = args[:2]
        duplicate = np.flatnonzero(d["current"][64:] & d["probe"][64:])[0]
        for arm in (0, 1, 5, 7):
            pred = y["pred"].copy()
            pred[2, 1, 1, duplicate, arm, 0] ^= 1
            with self.assertRaises(AssertionError):
                verify_actions(d, {**y, "pred": pred}, *args[2:])
        args[-1][1, 0, 2, 3, 0] ^= 1
        with self.assertRaises(AssertionError):
            verify_actions(*args)

    def test_invalid(self):
        args = list(panel())
        for i in range(2, 7):
            bad = args.copy()
            bad[i] = bad[i].astype(float)
            with self.assertRaises(ValueError):
                verify_actions(*bad)
        args[3][0, 0, 0, 5] = -2
        with self.assertRaises(ValueError):
            verify_actions(*args)
