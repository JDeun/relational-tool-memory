"""Symmetric code corruption must not reveal the stale route."""

import sqlite3
import unittest

import numpy as np
import rtm_repair_memodayblindmirror_data as m
from rtm_repair_memodayblindmirror_measure import build, create, read_cache


class BlindMirror(unittest.TestCase):
    def test_both_orientations(self):
        route = np.arange(64).reshape(32, 2)
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        create(db)
        totals = np.stack([-np.ones(32, int), np.ones(32, int)])
        masks = np.tile(np.arange(32) % 2 == 0, (2, 1))
        for fault, start in ((1, 0), (3, 4)):
            build(db, route, np.ones(32, np.int8), 1, fault)
            signs = [
                read_cache(db, route, totals, np.arange(32), masks, j, 0)[4][1]
                for j in range(8)
            ]
            expected = [1] * 8
            expected[start] = expected[start + 1] = expected[start + 3] = -1
            self.assertEqual(signs, expected)
        build(db, route, np.ones(32, np.int8), 1, 4)
        for arm in range(8):
            self.assertTrue(
                (
                    read_cache(db, route, totals, np.arange(32), masks, arm, 0)[4] == 1
                ).all()
            )

    def test_same_observations(self):
        s = m.read(9405)
        np.testing.assert_array_equal(
            s["sign"][..., :4, :, :], s["sign"][:, :, [0, 3, 2, 1, 4]][..., 4:, :, :]
        )
        np.testing.assert_array_equal(
            s["sign"][:, :, 0, :, 0], s["sign"][:, :, 2, :, 0]
        )
        self.assertTrue(m.read(9407)["reproduced"])
