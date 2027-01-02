"""Reconstruct a synthetic SQL trace and detect damaged counter or order fields."""

import unittest
from contextlib import closing

import numpy as np
from rtm_repair_memodaydefer_check import verify_calls
from rtm_repair_memodaydefer_design import design
from rtm_repair_memodaydefer_front import Front


def _toy():
    rng = np.random.default_rng(237)
    grid = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    flags = rng.integers(2, size=(2, 256, 32, 2))
    received = rng.integers(2, size=(2, 256, 32))
    # The first half shares errors and the second half does not.
    flags[1, :128] = flags[0, :128]
    received[1, :128] = received[0, :128]
    signs = (1 - 2 * received[..., None]) * (1 - 2 * flags)
    count = (signs[0] != signs[1]).sum(axis=-1)
    rank = count + np.random.default_rng(871302).random((256, 32))
    chosen = (-rank.reshape(-1, 8)).argsort(axis=1).argsort(axis=1) < 2
    checked = np.where(chosen.reshape(256, 32), 1 - received[0], -1)
    coupled = np.stack(
        [(np.delete(count, j, axis=1) == 2).sum(axis=1) <= 1 for j in range(32)], axis=1
    )
    ep = {
        "base": np.zeros((32, 2), dtype=np.int64),
        "newProbe": np.tile([[0, 1], [1, 0]], (16, 1)),
        "current": np.stack([rng.permutation(grid) for _ in range(32)]),
        "dates": np.tile([4, 7], (32, 1)),
        "flags": flags,
        "offers": np.tile([0, 1], (2, 256, 32, 1)),
        "received": received,
        "checked": checked,
        "coupled": coupled,
    }
    public = design(checked, np.arange(256) ^ 1)
    public["test"] = [str(j) for j in range(256)]
    raw = {
        k: np.zeros((128, 4), dtype=np.int64)
        for k in ("calls", "checks", "active", "misses")
    }
    raw["plan"] = public["plan"].copy()
    cache = [set() for _ in range(4)]
    expected = np.empty((4, 256, 2), dtype=np.int64)
    with closing(Front(public, ep)) as front:
        for row, arms in enumerate(raw["plan"]):
            step, batch = divmod(row, 32)
            ids = np.arange(8) + batch * 8
            for arm in arms:
                queries, checks = front.calls, front.rechecks
                _, pair, _ = front.fetch(
                    ids, public["orders"][step, ids], damaged=step == 2
                )
                expected[step, ids] = pair
                raw["calls"][row, arm] = front.calls - queries
                raw["checks"][row, arm] = front.rechecks - checks
                used = set(ids if arm == 1 else ids[pair[:, 0] != pair[:, 1]])
                raw["active"][row, arm] = len(used)
                raw["misses"][row, arm] = len(used - cache[arm])
                cache[arm].update(used)
    return public, ep, raw, expected


class DeferCheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.public, cls.ep, cls.raw, cls.expected = _toy()

    def test_signed_reconstruction(self):
        signs = verify_calls(self.public, self.ep, self.raw)
        np.testing.assert_array_equal(signs, self.expected)
        self.assertTrue(self.raw["misses"][32:64, 0].any())
        self.assertFalse(self.raw["misses"][64:].any())

    def test_discrepancies(self):
        for k, v in self.raw.items():
            altered = v.copy()
            altered[-1, -1] ^= 1
            with self.subTest(field=k), self.assertRaises(AssertionError):
                verify_calls(self.public, self.ep, {**self.raw, k: altered})
        for k in ("probe", "orders", "plan"):
            altered = self.public[k].copy()
            altered.flat[0] ^= 1
            with self.subTest(field=k), self.assertRaises(AssertionError):
                verify_calls({**self.public, k: altered}, self.ep, self.raw)
        for k in ("checked", "coupled"):
            altered = self.ep[k].copy()
            altered.flat[0] = (
                not altered.flat[0]
                if k == "coupled"
                else (-1 if altered.flat[0] >= 0 else 0)
            )
            with self.subTest(field=k), self.assertRaises(AssertionError):
                verify_calls(self.public, {**self.ep, k: altered}, self.raw)
