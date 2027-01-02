"""Synthetic, shuffled public grid for R8077 action verification."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_memoquotaact_direct import predict
from rtm_repair_memoquotaaudit_lookup import verify_actions


def fixture():
    rng = np.random.default_rng(431)
    grid = np.array(list(product(range(2), range(2), range(2), range(2), range(4))))
    rows = np.concatenate((grid, rng.permutation(grid)))
    t, p, flag, old, m = rows.T
    current, probe = m != 0, m != 1
    d = {
        "site": np.repeat(["north", "south"], 64),
        "transport": np.where(t, "mcp", "openapi"),
        "preferred": np.where(p, "slate", "amber"),
        "reliability": flag,
        "past": old,
        "current": current,
        "probe": probe,
        "weight": np.where(m < 2, 2, np.where(m == 2 + (old ^ flag), 3, 1)) / 128,
        "target": np.stack((p ^ (m == 1), np.where(m < 2, 8, m + 4)), axis=-1),
    }
    direct = predict(d)
    del d["target"], d["weight"]
    pred = np.zeros((2, 64, 10, 2), dtype=np.int8)
    public = np.stack((t, p, flag, old, current, probe), axis=-1)[64:]

    def model_actions(row, direction):
        provider, pref, marker, past, now, test = map(int, row)
        selected = int(direction != 0) * (past ^ (direction == -1))
        return (
            (provider ^ selected, 1 + 4 * marker + 2 * test + now),
            (pref ^ marker, 1 + 4 * selected + 2 * provider + now),
        )

    bank = {}
    for i, row in enumerate(public):
        for direction, arm in ((1, 0), (0, 5), (-1, 7)):
            pred[:, i, arm] = model_actions(row, direction)
        bank[tuple(row)] = direct[i, 0]
    choices = np.tile(
        np.array([[1, 0, -1, 0, 1, -1], [-1, 1, 0, -1, 0, 1]]), (2, 4, 1, 1)
    )
    choices[1] = -choices[1]
    public = public.reshape(2, 4, 8, 6)
    actions = np.empty((2, 4, 8, 6, 3, 2), dtype=np.int8)
    for i, j, k, s in np.ndindex(2, 4, 8, 6):
        row = public[i, j, k].copy()
        direction = choices[i, j, row[0], s]
        actions[i, j, k, s, :2] = model_actions(row, direction)
        if direction == -1:
            row[3] = 1 - row[3]
        table = bank[tuple(row)] if direction else direct[8 * (4 * i + j) + k, 2]
        actions[i, j, k, s, 2] = table
    return d, {"pred": pred, "direct": direct}, public, choices, actions


class PublicLookup(unittest.TestCase):
    def test_all_readers_and_directions(self):
        d, y, public, choices, actions = fixture()
        self.assertTrue(verify_actions(d, y, public, choices, actions))
        with self.assertRaises(AssertionError):
            verify_actions(d, y, public, choices[:, :, ::-1], actions)
        for reader, strategy in np.ndindex(3, 6):
            changed = actions.copy()
            changed[0, 1, 2, strategy, reader, 0] ^= 1
            with self.assertRaises(AssertionError):
                verify_actions(d, y, public, choices, changed)

    def test_frozen_pair_consistency_and_table(self):
        d, y, public, choices, actions = fixture()
        i = np.flatnonzero(d["current"][64:] & d["probe"][64:])[0]
        for arm in (0, 5, 7):
            damaged = y["pred"].copy()
            damaged[1, i, arm, 0] ^= 1
            with self.assertRaises(AssertionError):
                verify_actions(d, {**y, "pred": damaged}, public, choices, actions)
        for arm in (0, 2):
            damaged = y["direct"].copy()
            damaged[i, arm, 0] ^= 1
            with self.assertRaises(AssertionError):
                verify_actions(d, {**y, "direct": damaged}, public, choices, actions)

    def test_invalid_arrays(self):
        d, y, public, choices, actions = fixture()
        bad_public = public.copy()
        bad_public[0, 0, 0, 4:] = 0
        for bad in (
            (public[..., :-1], choices, actions),
            (bad_public, choices, actions),
            (public, choices * 2, actions),
            (public, choices[:, :, :1], actions),
            (public, choices, actions.astype(float)),
            (public, choices, actions[..., :2, :]),
        ):
            with self.assertRaises(ValueError):
                verify_actions(d, y, *bad)
