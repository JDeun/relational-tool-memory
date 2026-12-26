"""Recheck the frozen reader, recheck choices and noisy-source guard, R7949–7956."""

import unittest
from math import comb

import numpy as np
from test_repair_memofield_results import confirm, get
from test_repair_memopersistregret_results import same


def contrasts(y, gain, lead, minimum, guard=True):
    # Each family contributes one paired difference, including every rate.
    for delta, key, adjusted in (
        (gain, "gain", "adjusted"),
        (lead, "lead", "againstDirect"),
    ):
        confirm(delta, y[adjusted])
        same(delta.mean(1), y[key])
    keep = (gain.mean(1) >= minimum - 1e-12).all(1) & (y["adjusted"] <= 0.05).all(1)
    direct = (lead.mean(1) >= 0.02 - 1e-12).all(1) & (y["againstDirect"] <= 0.05).all(1)
    same(y["keep"], keep & guard)
    same(y["directPass"], direct)
    same(y["superior"], keep & guard & direct)


def scores(n):
    y = get(n)
    for k, v in get(n + 1).items():
        same(y[k], v)
    groups = y["groups"]
    avg = groups.mean((2, 3) if n == 7955 else 2)
    same(y["overall"], groups.mean(1))
    same(y["summary"], avg.mean(1))
    return y, avg


def allocations(y, avg, ridge, guard=True):
    primary = avg[..., 0, :1]
    gain = primary - avg[..., 0, 1 : ridge + 1]
    direct = [avg[..., m, 0] for m in (1, 2, 6, 8)]
    lead = primary - np.stack([*direct, avg[..., 8, ridge]], -1)
    contrasts(y, gain, lead, 0.005, guard)
    same(y["vsNone"], (avg[..., :5] - avg[..., 5:6]).mean(1))


def counts(p):
    return np.array([comb(12, k) * p**k * (1 - p) ** (12 - k) for k in range(13)])


class Separate(unittest.TestCase):
    def test_reader(self):
        z, old = get(7948), get(7933)
        y, avg = scores(7949)
        for k in ("coef", "mix", "rates"):
            same(z[k], old[k])
        new_cols, old_cols = [7, 8, 10, 11, 12, 13], [7, 8, 0, 1, 5, 6]
        same(z["vote"][..., new_cols], old["vote"][..., old_cols])
        same(y["groups"][..., new_cols], get(7934)["groups"][..., old_cols])
        for profile in range(3):
            same(z["vote"][:, profile, ..., 9], z["vote"][:, 1, ..., 0])

        control = np.stack([get(n)["control"] for n in (7946, 7947)])
        self.assertEqual(control.shape, (2, 3, 2, 120, 4))
        np.testing.assert_array_equal(control[..., 0], 0)
        kl = control[..., 1].mean(-1)
        changed = (control[..., 2] != control[..., 3]).mean(-1)
        same(y["kl"], kl)
        same(y["changed"], changed)
        preserved = ((kl <= 0.02) & (changed <= 0.05)).all((1, 2))
        same(y["preserved"], preserved)
        self.assertTrue(preserved.all())

        primary = avg[..., :1]
        gain = primary - avg[..., [3, 10]]
        lead = primary - avg[..., [1, 2, 5, 6, 7, 8, 11, 12, 13]]
        contrasts(y, gain, lead, 0.01, preserved)
        diagnostic = primary - avg[..., [4, 9, 14, 15, 16]]
        confirm(diagnostic, y["againstDiagnostic"])
        same(diagnostic.mean(1), y["diagnostic"])

    def test_recheck(self):
        y, avg = scores(7952)
        np.testing.assert_array_equal(
            y["returns"], get(7945)["runs"][:, :2, 1:].astype(np.int64)
        )
        same(y["groups"][..., 5], get(7949)["groups"])
        allocations(y, avg, 4)

    def test_noisy_recheck(self):
        y, avg = scores(7955)
        prior = get(7952)
        np.testing.assert_array_equal(y["returns"], prior["returns"])
        g = y["groups"]
        same(g[:, :, :, 0, :, 4], prior["groups"][..., 0])
        for u in range(4):
            same(g[:, :, :, u, :, 5], prior["groups"][..., 5])
        # A recheck is skipped iff both original error counts are <= the new count.
        for i, (old, recent) in enumerate(get(7948)["rates"]):
            skip = counts(old).cumsum() * counts(recent).cumsum()
            for u, error in enumerate((0, 0.10, 0.25, 0.45)):
                same(y["calls"][i, u], 1 - counts(error) @ skip)
        same(y["byError"], g.mean((1, 2)))
        noisy = g[:, :, :, 3, 0]
        guard = (noisy[..., 0] - noisy[..., 5]).mean((1, 2))
        same(y["guard"], guard)
        allocations(y, avg, 3, guard >= -0.01 - 1e-12)
