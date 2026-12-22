"""Constructed report errors, routing reversals and competing paired readers."""

import unittest

import numpy as np
from rtm_repair_memobranchrisk_check import check


def fixture():
    rng = np.random.default_rng(477)
    group = rng.permutation(np.repeat(np.arange(16), 8))
    left = group % 8 < 4
    target = rng.integers(2, size=(128, 8))
    excluded = rng.integers(8, size=(2, 128))
    reply = target[np.arange(128), excluded]
    keep = np.arange(8) != excluded[..., None]
    table = np.broadcast_to(
        ~target.astype(bool)[None, :, None, :, None], (2, 128, 3, 8, 26)
    ).copy()
    outcome = np.broadcast_to(
        ~target.astype(bool)[None, :, :, None], (2, 128, 8, 8)
    ).copy()
    for m, i in np.ndindex(2, 128):
        # The observed row is wrong everywhere. The slot requires a truthful
        # branch. Off always succeeds and must stay out of direct maxima.
        table[m, i, 1 + reply[m, i], :, 0] ^= keep[m, i]
        table[m, i, :, :, 1] ^= keep[m, i]
        table[m, i, 0, :, 2 if left[i] else 25] ^= keep[m, i]
        outcome[m, i, :, reply[m, i]] ^= keep[m, i]

    mass = np.zeros((2, 4, 2, 2))
    route = np.zeros((2, 2, 128, 4, 2, 2, 26), np.uint8)
    rule = np.full((2, 2, 128, 4, 2, 2), 7, np.uint8)
    # Reverse the channel and the first reader's decision together at one
    # specific history. The second model does the opposite on every event.
    for env, p in enumerate((7 / 8, 1 / 4)):
        for old, fresh in np.ndindex(4, 2):
            reverse = int((old, fresh) == (3, 0))
            mass[env, old, fresh, 1 - reverse] = p / 8
            mass[env, old, fresh, reverse] = (1 - p) / 8
            for m, r in np.ndindex(2, 2):
                route[env, m, :, old, fresh, r, 0] = 1 + (r ^ reverse ^ m)
                if reverse:
                    rule[env, m, :, old, fresh, r] = r
    h = {"outcome": outcome, "mass": mass, "route": route, "mapRule": rule}

    # Competing reference policies and readers each cover complementary families.
    ref = np.zeros((2, 2, 128, 6, 3))
    ref[..., 1, 1] = left
    ref[..., 2, 1] = ~left
    ref[..., 3, 1] = 0.25
    ref[..., 4, 2] = 1
    ref[..., 0] = 1 - ref[..., 1:].sum(axis=-1)
    rate = np.zeros((2, 2, 177))
    primary = np.array([[7 / 8, 1 / 8], [1 / 4, 3 / 4]])
    rate[..., 0] = primary
    rate[..., 1] = 1
    rate[..., [2, 25]] = 0.5
    rate[..., 26] = np.array([[1 / 64], [3 / 32]])
    rate[..., 27:33] = [0, 0.5, 0.5, 0.25, 0, 0]
    rate[..., 33::24] = [0.5, 0, 0.5, 0.375, 0, 0.5]
    rate[..., 56::24] = [0.5, 0.5, 0, 0.375, 0, 0.5]
    delta = primary[..., None] - np.full(4, 0.5)
    delta[..., 2] = primary - rate[..., 26]
    interval = np.repeat(delta[..., None], 2, axis=-1)
    draw = np.random.default_rng(825104).integers(8, size=(4096, 2, 8))
    share = (draw < 4).mean(axis=(1, 2))
    best = np.maximum(share, 1 - share)
    for env, m in np.ndindex(2, 2):
        interval[env, m, [0, 1, 3]] = np.percentile(primary[env, m] - best, [2.5, 97.5])
    useful = (delta[..., 0] >= 0.005) & (interval[..., 0, 0] > 0)
    z = {
        "rate": rate,
        "delta": delta,
        "interval": interval,
        "useful": useful,
        "internal": useful.copy(),
    }
    return h, table, reply, target, keep, group, ref, z


class BranchRiskTest(unittest.TestCase):
    def test_exact_event_weights_and_reselected_controls(self):
        args = fixture()
        actual = check(*args)
        for key, value in args[-1].items():
            np.testing.assert_array_equal(actual[key], value)
        self.assertTrue(actual["internal"][0, 0])
        self.assertFalse(actual["useful"][0, 1])
        self.assertLess(actual["interval"][0, 0, 3, 0], actual["delta"][0, 0, 3])

    def test_tied_map_blocks_internal_and_six_hits_do_not_count(self):
        h, table, reply, target, keep, group, ref, z = fixture()
        # Reuse the branch chosen by the primary reader as the rule index.
        h["mapRule"][:] = h["route"][..., 0] - 1
        z["rate"][..., 26] = z["rate"][..., 0]
        z["delta"][..., 2] = z["interval"][..., 2, :] = 0
        z["internal"][:] = False
        six = keep & (keep.cumsum(axis=2) <= 6)
        table[..., 4] ^= six[:, :, None]
        table ^= ~keep[:, :, None, :, None]
        h["outcome"] ^= ~keep[..., None]
        check(h, table, reply, target, keep, group, ref, z)

    def test_invalid_mass_or_changed_result(self):
        args = fixture()
        args[-1]["rate"][1, 0, 176] += 1e-10
        with self.assertRaisesRegex(AssertionError, "rate"):
            check(*args)
        args[0]["mass"][0, 0, 0, 0] += 0.01
        with self.assertRaisesRegex(ValueError, "probabilities"):
            check(*args)
