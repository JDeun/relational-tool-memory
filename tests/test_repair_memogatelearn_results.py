"""Regression checks for R7978–7980 and the frozen R7984–7986 gate transfer."""

import unittest
from math import comb

import numpy as np
from test_repair_memofield_results import confirm, get
from test_repair_memopersistregret_results import same
from test_repair_memotransfercheck_results import displayed, references

# Matching ungated or fixed-mask columns in the gate and R7969 reader orders.
GATE = (1, 2, 3, 7, 8, 9, 10, 11, 12, 16, 17)
RAW = (0, 14, 15, 1, 2, 5, 6, 7, 8, 11, 12)


def check_controls(x, actions, y):
    g = y["groups"]
    np.testing.assert_equal(g.shape, (2, 16, 5, 2, 19))
    np.testing.assert_equal(actions.shape, (3, 169, 64, 2, 2, 2, 3))
    np.testing.assert_equal(y["frequency"].shape, (3, 5, 2, 3, 3))
    np.testing.assert_array_equal(np.isin(actions, (0, 1, 2)), True)
    same(y["frequency"].sum(-1), 1)
    same(y["summary"], g.mean((1, 2)))
    v = x["vote"]
    # Use two unused columns to replay the rule which drops the old channel
    # only on profile zero and the recent channel only on profile two.
    audit = v.copy()
    for profile, (internal, direct) in enumerate(((14, 11), (0, 8), (15, 12))):
        audit[:, profile, ..., 3] = v[:, profile, ..., internal]
        audit[:, profile, ..., 4] = v[:, profile, ..., direct]
    i, j = np.indices((13, 13)).reshape(2, -1)
    profiles = np.where(np.abs(i - j) < 2, 1, 2 * (i < j))
    same(profiles, x["profile"])
    for reader in range(3):
        if reader < 2:
            full, drop_old, drop_recent = (
                v[reader, ..., 0],
                v[reader, ..., 14],
                v[reader, ..., 15],
            )
        else:
            full, drop_old, drop_recent = v[0, ..., 8], v[0, ..., 11], v[0, ..., 12]
        for slot, candidate in enumerate((drop_old, drop_recent), 1):
            identical = (full == candidate)[profiles]
            if np.any(actions[reader][identical] == slot):
                raise AssertionError("Suppressed a channel without changing the vote")

    def binomial(rate):
        return np.array(
            [comb(12, n) * rate**n * (1 - rate) ** (12 - n) for n in range(13)]
        )

    # The probability of the two observed implementations disagreeing is
    # e(1-f)+f(1-e) before a check and (e+f)/2 after an exact uniform check.
    # Uniform truth splits the remaining mass equally over the 00 and 11 pairs.
    shares = np.stack([(actions == k).mean((2, 3)) for k in range(3)], axis=-1)
    for index, (e, f) in enumerate(x["rates"]):
        mass = np.outer(binomial(e), binomial(f)).ravel()
        mix = np.bincount(profiles, weights=mass)
        same(x["mix"][index], mix)
        raw = references(audit, mix, (e, f)).swapaxes(-2, -1)
        same(
            np.take(g[:, :, index], (*GATE, 4, 18), axis=-1),
            np.take(raw, (*RAW, 3, 4), axis=-1),
        )
        for condition, disagree in enumerate((e * (1 - f) + f * (1 - e), (e + f) / 2)):
            p = np.array([[1 - disagree, disagree], [disagree, 1 - disagree]]) / 2
            expected = np.einsum("mahbrk,a,hb->mrk", shares, mass, p, optimize=True)
            same(y["frequency"][:, index, condition], expected)


def check_gates(y, preserved):
    g = y["groups"]

    def contrast(condition, others, key, test, threshold):
        paired = np.stack(
            [(g[..., condition, 0] - g[..., condition, k]).mean(2) for k in others],
            axis=-1,
        )
        confirm(paired, y[test])
        same(paired.mean(1), y[key])
        return ((paired.mean(1) >= threshold - 1e-12) & (y[test] <= 0.05)).all(1)

    signal = contrast(0, [1], "vsFull", "againstFull", 0.005)
    gain = contrast(0, range(2, 7), "gain", "adjusted", 0.005)
    direct = contrast(0, range(7, 19), "lead", "againstDirect", 0.02)
    contrast(1, [1], "guard", "againstChecked", -0.01)
    # The auxiliary guard uses the size of the loss, regardless of significance.
    keep = signal & gain & (y["guard"][:, 0] >= -0.01 - 1e-12)
    same(y["signal"], signal)
    same(y["keep"], keep)
    same(y["directPass"], direct)
    same(y["superior"], keep & direct & preserved)


class GateResults(unittest.TestCase):
    def test_development(self):
        y = get(7979)
        for k, v in get(7980).items():
            same(y[k], v)
        check_controls(get(7969), get(7978)["actions"], y)
        check_gates(y, True)
        prior = get(7970)["groups"]
        baseline = np.stack((prior[..., 6], prior[..., 1]), axis=-2)
        same(np.take(y["groups"], GATE, axis=-1), np.take(baseline, RAW, axis=-1))

    def test_transfer(self):
        d, x, y = get(7981), get(7984), get(7985)
        for k, v in get(7986).items():
            same(y[k], v)
        same(d["gateWeights"], get(7978)["weights"])
        same(x["coef"], get(7948)["coef"])
        check_controls(x, x["actions"], y)
        preserved = []
        for model, n in enumerate((7982, 7983)):
            raw = get(n)
            full = raw["logits"][..., 0, :]
            clean = np.stack((full[:, :, :, 0, 0], full[:, :, :, 1, 1]), axis=3)
            same(displayed(full), x["vote"][model, ..., 0])
            for k, expected in (
                ("live", full),
                ("restored", clean),
                ("restoredCheck", clean),
            ):
                actual = raw[k].reshape(expected.shape)
                np.testing.assert_allclose(actual, expected, atol=0.003, rtol=0)
                same(displayed(actual), displayed(expected))
            controls = np.concatenate(
                (raw["control"][None], raw["maskedControl"]), axis=0
            )
            self.assertEqual(controls.shape, (3, 3, 2, 120, 4))
            np.testing.assert_array_equal(controls[..., 0], 0)
            for channel in (1, 2):
                same(controls[channel, ..., 2], controls[0, ..., 2])
            kl = controls[..., 1].mean(-1)
            changed = (controls[..., 2] != controls[..., 3]).mean(-1)
            preserved.append((kl <= 0.02).all() and (changed <= 0.05).all())
        same(y["preserved"], np.array(preserved))
        check_gates(y, np.array(preserved))
