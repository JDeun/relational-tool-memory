"""Synthetic tests for the paired source and target audit environments."""

import unittest

import numpy as np
from rtm_repair_memoauditscope_env import world


class TestAuditScopeWorld(unittest.TestCase):
    def test_layout_and_coupling(self):
        base, shift = world(0), world(1)
        for x in (base, shift):
            self.assertEqual(
                set(x), {"state", "inversion", "outside", "inside", "error", "order"}
            )
            for key, value in x.items():
                self.assertEqual(
                    value.shape, (8192,) if key in ("order", "error") else (32, 32)
                )
                self.assertEqual(
                    value.dtype.kind, "i" if key in ("order", "state") else "b"
                )
            np.testing.assert_array_equal(
                np.sort(x["order"].reshape(64, 128), axis=1),
                np.tile(np.arange(128), (64, 1)),
            )
        for field in ("state", "outside", "order"):
            np.testing.assert_array_equal(base[field], shift[field])
        self.assertFalse(base["inversion"].any())
        np.testing.assert_array_equal(base["inside"], base["outside"])
        same = ~shift["inversion"] | (shift["state"] == 1)
        np.testing.assert_array_equal(base["inside"][same], shift["inside"][same])
        index = np.repeat(same.ravel(), 8)
        np.testing.assert_array_equal(base["error"][index], shift["error"][index])
        self.assertTrue(np.any(base["inside"] != shift["inside"]))
        self.assertTrue(np.any(base["error"] != shift["error"]))

    def test_stepwise_replay(self):
        rng = np.random.default_rng(820001)
        states = np.zeros((32, 32), dtype=int)
        states[:, 0] = rng.integers(3, size=32)
        for row in states:
            for t, u in enumerate(rng.random(31), start=1):
                offset = 2 if u < 0.05 else int(u < 0.10)
                row[t] = (row[t - 1] + offset) % 3
        inverted = np.zeros_like(states, dtype=bool)
        inverted[:, 0] = rng.integers(2, size=32)
        for row in inverted:
            for t, u in enumerate(rng.random(31), start=1):
                row[t] = row[t - 1] ^ (u < 1 / 16)
        audits = rng.random(1024)
        reports = rng.random(8192)
        order = np.stack([rng.permutation(np.arange(128)) for _ in range(64)])
        q = np.choose(states.ravel(), [0.9, 0.5, 0.1])
        for flag in (0, 1):
            x = world(flag)
            expected = q.copy()
            if flag:
                np.testing.assert_array_equal(x["inversion"], inverted)
                expected[inverted.ravel()] = 1 - expected[inverted.ravel()]
            np.testing.assert_array_equal(x["state"], states)
            np.testing.assert_array_equal(x["outside"].ravel(), audits < q)
            np.testing.assert_array_equal(x["inside"].ravel(), audits < expected)
            np.testing.assert_array_equal(x["error"], reports >= np.repeat(expected, 8))
            np.testing.assert_array_equal(x["order"], order.ravel())

    def test_reject_invalid_environment(self):
        for flag in (-1, 2, 0.5, "0", None):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                world(flag)
