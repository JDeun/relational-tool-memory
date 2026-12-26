"""Synthetic coverage and positive-gain witnesses for the hard-write bounds."""

import unittest

import numpy as np
from rtm_repair_memostillbound_verify import _bounds, _recover, _reference


def _fixture():
    q, a, b = np.indices((2, 2, 2)).reshape(3, 8)
    rules = np.array([1 - q, q, 1 - a, a, 1 - b, b, a ^ b, 1 ^ a ^ b])
    labels = np.arange(256) % 8
    episode = rules[labels].copy()
    episode[np.arange(256), np.arange(256) // 8 % 8] ^= 1
    support = np.count_nonzero(episode[:, None] != rules, axis=2) < 4
    first = (support @ rules == 2).argmax(1)
    rng = np.random.default_rng(8373)
    order = rng.random((256, 8)).argsort(1)
    direct = rules[:, order].transpose(1, 0, 2).astype(bool)
    target = direct[np.arange(256), labels]
    keep = order != first[:, None]
    truth = {"target": target, "rule": labels, "keep": keep, "reply": target[~keep]}
    zero = np.zeros_like(q)
    bits = np.stack((zero, a, zero, b, q), axis=1)[order]
    data = {"episode": episode, "bits": np.concatenate((bits[:128], bits))}
    slots = np.empty((256, 2, 4), int)
    actual = rng.random((256, 8, 8)) < 0.5
    scores = rng.normal(size=(256, 3, 8))
    old = {"scores": scores, "fingerprint": np.arange(5)}
    extra = {"scores": scores.copy(), "fingerprint": np.arange(5)}
    for bit in (0, 1):
        for i, state in enumerate(first):
            good = rules[:, state] == bit
            slots[i, bit] = np.r_[
                np.flatnonzero(good & support[i]), np.flatnonzero(good & ~support[i])
            ]
        for k, name in enumerate(("best", "other", "outside", "fourth")):
            answer = actual[np.arange(256), slots[:, bit, k]]
            dest = extra if k == 3 else old
            dest[name + str(bit)] = np.stack(
                (np.zeros_like(answer), answer), -1
            ).astype(np.float32)
    old.update(slot=slots[:, :, :3], repeat0=old["best0"].copy())
    extra.update(missing=slots[:, :, 3], common=old["best0"].copy())
    return data, truth, direct, support, actual, old, extra


class HardWriteBoundTest(unittest.TestCase):
    def test_reassemble_all_eight_writes_and_reject_missing_or_changed_slot(self):
        v, truth, direct, support, actual, old, extra = _fixture()
        ref, mask = _reference(v, truth)
        np.testing.assert_array_equal(ref, direct)
        np.testing.assert_array_equal(mask, support)
        output = _recover(old, extra, ref, mask, truth["keep"])
        np.testing.assert_array_equal(output, actual)
        extra["common"][0, 0, 1] += 0.5
        with self.assertRaises(AssertionError):
            _recover(old, extra, ref, mask, truth["keep"])
        extra["common"] = old["best0"].copy()
        extra["missing"][0, 1] = old["slot"][0, 1, 2]
        with self.assertRaises(ValueError):
            _recover(old, extra, ref, mask, truth["keep"])

    def test_fixed_vs_per_state_and_two_percent_cutoff(self):
        _, truth, direct, *_ = _fixture()
        keep, target = truth["keep"], truth["target"]
        internal = direct.copy()
        zero = _bounds(internal, direct, target, keep)
        np.testing.assert_array_equal(zero["counts"], 0)
        # A complete correction of the complementary rule wins with one rule.
        for i in range(5):
            internal[i, truth["rule"][i] ^ 1] = target[i]
        for i in (5, 6, 7):
            # One extra correct row makes per-state selection strictly better.
            # For request 6 it is the omitted query. On request 7 a different
            # row is impossible to answer correctly, even with an oracle.
            state = np.flatnonzero(keep[i] if i != 6 else ~keep[i])[0]
            internal[i, truth["rule"][i] ^ 1, state] = target[i, state]
        blocked = np.flatnonzero(keep[7])[1]
        internal[7, :, blocked] = ~target[7, blocked]
        z = _bounds(internal, direct, target, keep)
        np.testing.assert_array_equal(z["counts"], [47, 8, 5, 6])
        np.testing.assert_array_equal(z["excluded"], [True, False])
        np.testing.assert_array_equal(np.flatnonzero(z["fixed"]), np.arange(5))
        np.testing.assert_array_equal(np.flatnonzero(z["free"]), np.arange(6))
