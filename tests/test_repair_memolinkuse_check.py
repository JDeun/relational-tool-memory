"""Synthetic joint service choices with time and language specific controls."""

import unittest

import numpy as np
from rtm_repair_memolinkuse_check import check


def fixture():
    now = np.arange(8192) % 4
    truth = np.column_stack((now, (now + 1) % 4))
    target = np.tile([[6, 6], [6, 7], [7, 6], [7, 7]], (32, 1, 1))
    target[1::2] = 13 - target[1::2]
    state = np.repeat(truth[:, None], 21, axis=1)
    state[:, 10, 1] ^= 1
    state[:, 20, 0] ^= 3
    correct = np.zeros((2, 2, 32, 2, 26), dtype=bool)
    correct[:, 0] = True
    correct[0, 1, :, :, 0] = True
    correct[1, 1, 16:, :, 0] = True
    correct[:, 1, 16:, :, 2] = True
    correct[:, 1, :, 0, 4] = True
    correct[:, 1, ::2, :, 9] = True
    correct[:, 1, 1::2, :, 25] = True
    amount = np.broadcast_to(
        target[:, :, None, :, None], (2, 2, 32, 4, 2, 2, 26)
    ).copy()
    # Display failures flip request 0 alone. The state errors always
    # flip request 1, so the two types of mistakes cannot cancel here.
    first = amount[..., 0, :]
    first[:] = np.where(correct[:, :, :, None], first, 13 - first)
    total = correct.sum(axis=3) * 256
    by_pair = np.repeat(total[:, :, :, None, :], 21, axis=3) * 2
    by_pair[:, :, :, [10, 20]] //= 2
    counts = by_pair.sum(axis=2)
    times = np.repeat((counts // 2)[:, :, None], 2, axis=2)
    times[:, :, 0, 10] = counts[:, :, 10]
    times[:, :, 1, 10] = 0
    times[:, :, 0, 20] = 0
    times[:, :, 1, 20] = counts[:, :, 20]
    delta = np.array([[0.5, 0.5, 1, 0.5, 0.5], [0.25, 0, 0.5, 0, 0]])
    interval = np.repeat(delta[..., None], 2, axis=2)
    draw = np.random.default_rng(815802).integers(16, size=(4096, 2, 16))
    odd = (draw % 2).mean((1, 2))
    interval[0, 4] = np.quantile(np.minimum(odd, 1 - odd), [0.025, 0.975])
    interval[1, 4] = interval[0, 4] - 0.5
    z = {
        "byPair": by_pair,
        "counts": counts,
        "times": times,
        "rate": counts / 32768,
        "delta": delta,
        "interval": interval,
        "improved": np.array([True, False]),
        "internal": np.array([True, False]),
    }
    return truth, target, {"state": state, "amount": amount}, z


class LinkUseCheck(unittest.TestCase):
    def test_time_and_display_denominators(self):
        truth, target, h, z = fixture()
        result = check(truth, target, h, z)
        for field in ("counts", "delta", "interval"):
            np.testing.assert_array_equal(result[field], z[field])
        np.testing.assert_array_equal(
            result["counts"][0, 1, 0, [0, 3, 4]], [32768, 0, 16384]
        )
        self.assertLess(result["interval"][0, 4, 0], 0.5)

    def test_direct_u_tie_blocks_only_internal_gate(self):
        truth, target, h, z = fixture()
        h["amount"][0, 1, ..., 23] = h["amount"][0, 1, ..., 0]
        for key in ("counts", "rate", "times", "byPair"):
            z[key][0, 1, ..., 23] = z[key][0, 1, ..., 0]
        z["delta"][0, 4] = 0
        z["interval"][0, 4] = 0
        z["internal"][0] = False
        check(truth, target, h, z)

    def test_reject_swapped_times_and_changed_policy(self):
        truth, target, h, z = fixture()
        with self.assertRaisesRegex(AssertionError, "times"):
            check(truth, target, h, {**z, "times": z["times"][:, :, ::-1]})
        h["state"][0, 10, 1] ^= 1
        with self.assertRaisesRegex(AssertionError, "byPair"):
            check(truth, target, h, z)

    def test_reject_malformed_inputs_and_summary(self):
        truth, target, h, z = fixture()
        for name in ("interval", "improved", "internal", "rate"):
            bad = z[name].copy()
            bad.flat[0] = 0 if bad.flat[0] else 1
            with self.subTest(field=name), self.assertRaisesRegex(AssertionError, name):
                check(truth, target, h, {**z, name: bad})
        with self.assertRaisesRegex(ValueError, "target"):
            check(truth, target[:, :, :1], h, z)
        h["amount"][0, 0, 0, 0, 0, 0, 0] = 8
        with self.assertRaisesRegex(ValueError, "amount"):
            check(truth, target, h, z)
