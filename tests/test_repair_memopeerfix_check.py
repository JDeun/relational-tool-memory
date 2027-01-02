"""Constructed memory switches, wrong-report branches and paired family draws."""

import unittest

import numpy as np
from rtm_repair_memopeerfix_check import check


def fixture():
    rng = np.random.default_rng(240)
    group = rng.permutation(np.repeat(np.arange(16), 8))
    target = rng.integers(2, size=(128, 8))
    query = rng.integers(8, size=(2, 128))
    keep = np.arange(8) != query[..., None]
    reply = target[np.arange(128), query]
    current = np.broadcast_to(
        ~target.astype(bool)[None, None, :, None, :, None], (2, 2, 128, 2, 8, 26)
    ).copy()
    reverse = np.zeros((2, 2, 128, 2, 3), bool)
    reverse[..., 1] = True
    for world, m, i, bit in np.ndindex(2, 2, 128, 2):
        wrong = int(bit != reply[m, i])
        # Both models succeed in the original orientation for a correct
        # report, and in the inverted orientation for an incorrect one.
        if world == wrong:
            current[world, m, i, bit, :, 0] ^= keep[m, i]
        # Model 0 switches to the successful orientation for both reports.
        # Model 1 always selects the clean orientation.
        reverse[world, m, i, bit, 0] = bool(world ^ (wrong if m == 0 else 0))
        current[world, m, i, bit, :, 1] ^= keep[m, i]
        reader = 2 if group[i] % 8 < 4 else 25
        current[world, m, i, bit, :, reader] ^= keep[m, i]
    counts = np.zeros((2, 2, 2, 3, 26), np.int64)
    counts[..., 1] = 128
    counts[..., [2, 25]] = 64
    counts[:, 0, :, 0, 0] = 128
    counts[:, 1, 0, 0, 0] = 128
    counts[0, :, 1, 1, 0] = counts[1, :, 0, 1, 0] = 128
    counts[0, :, 0, 2, 0] = counts[1, :, 1, 2, 0] = 128
    rate = np.zeros((3, 2, 3, 26))
    rate[..., 1] = 1
    rate[..., [2, 25]] = 0.5
    rate[:, :, 0, 0] = [1, 0.9]
    rate[:, :, 1, 0] = np.array([0.18, 0.5, 0.82])[:, None]
    rate[:, :, 2, 0] = np.array([0.82, 0.5, 0.18])[:, None]
    delta = rate[:, :, 0, 0, None] - np.stack(
        (rate[:, :, 1, 0], rate[:, :, 2, 0], np.full((3, 2), 0.5)), axis=-1
    )
    interval = np.repeat(delta[..., None], 2, axis=-1)
    draw = np.random.default_rng(826904).integers(8, size=(4096, 2, 8))
    left = (draw < 4).mean(axis=(1, 2))
    best = np.maximum(left, 1 - left)
    for model, base in enumerate((1, 0.9)):
        interval[:, model, 2] = np.percentile(base - best, [2.5, 97.5])
    z = {
        "counts": counts,
        "rate": rate,
        "delta": delta,
        "interval": interval,
        "useful": np.ones((3, 2), bool),
        "internal": np.ones((3, 2), bool),
    }
    return current, reverse, reply, target, keep, group, z


class PeerFixTest(unittest.TestCase):
    def test_report_unchanged_and_reselection(self):
        args = fixture()
        z = check(*args)
        self.assertLess(z["interval"][1, 0, 2, 0], 0.5)
        current, _, _, _, keep, _, _ = args
        # The observed row is ignored. Six correct answers cannot rescue a word.
        current ^= ~keep[None, :, :, None, :, None]
        current[..., 8] ^= (keep & (keep.cumsum(axis=-1) <= 6))[None, :, :, None]
        check(*args)

    def test_selective_equals_never(self):
        args = fixture()
        reverse, z = args[1], args[-1]
        reverse[:, 0, ..., 0] = False
        z["counts"][:, 0, :, 0] = z["counts"][:, 0, :, 2]
        z["rate"][:, 0, 0] = z["rate"][:, 0, 2]
        loss = z["delta"][:, 0, 1].copy()
        z["delta"][:, 0] -= loss[:, None]
        z["interval"][:, 0] -= loss[:, None, None]
        z["useful"][:, 0] = z["internal"][:, 0] = False
        actual = check(*args)
        np.testing.assert_array_equal(actual["interval"][:, 0, 1], 0)

    def test_third_policy_can_supply_direct_maximum(self):
        args = fixture()
        current, _, _, _, keep, _, z = args
        # This reader is accurate only in the initial clean orientation.
        # Replace the selective rule on model 1 with always reversing, so
        # never reversing is the strongest direct path at low corruption.
        args[1][:, 1, ..., 0] = True
        current[0, 1, ..., 14] ^= keep[1, :, None, :]
        z["counts"][1, 1, :, :2, 14] = 128
        z["counts"][0, 1, :, 2, 14] = 128
        z["counts"][:, 1, :, 0, 0] = z["counts"][:, 1, :, 1, 0]
        z["rate"][:, 1, 0, 0] = z["rate"][:, 1, 1, 0]
        z["rate"][:, 1, :2, 14] = np.array([0.1, 0.5, 0.9])[:, None]
        z["rate"][:, 1, 2, 14] = [0.9, 0.5, 0.1]
        z["delta"][:, 1] = [[0, -0.64, -0.72], [0, 0, 0], [0, 0.64, -0.08]]
        z["interval"][:, 1] = z["delta"][:, 1, :, None]
        z["interval"][1, 1, 2] = z["interval"][1, 0, 2] - 0.5
        z["useful"][:, 1] = z["internal"][:, 1] = False
        check(*args)

    def test_invalid_score_and_mask(self):
        args = fixture()
        args[-1]["delta"][1, 0, 0] += 1e-10
        with self.assertRaisesRegex(AssertionError, "delta"):
            check(*args)
        args[4][0, 0] = False
        with self.assertRaisesRegex(ValueError, "seven"):
            check(*args)
