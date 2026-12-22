"""Synthetic R8181 audits with explicit stream and quantity outcomes."""

import unittest

import numpy as np
from rtm_repair_memofollowuse_check import check


def fixture():
    rng = np.random.default_rng(826)
    kind = rng.permutation(np.arange(8192) % 8)
    truth = rng.integers(2, size=(8192, 2, 2)).astype(bool)
    correct = np.zeros((2, 8192, 2, 2, 6, 3, 20), bool)
    correct[..., 1, :, :] = True  # Competing policies must not enter the comparisons.
    correct[..., 0, 2, 0] = True
    correct[0, :, :, :, 0, 0, 0] = True
    correct[1, :, :, 0, 0, 0, 0] = True
    correct[:, :, 0, :, 0, 1, 0] = True
    correct[:, :, 0, 0, 0, 2, 1] = True
    correct[1, :, :, :, 0, 2, 3] = True
    correct[..., 0, 2, 2] = True
    correct[:, :, 1, 1, 0, 2, 2] = False
    # Two direct readers win on opposite stream halves and different distributions.
    correct[:, :4096, :, :, 0, 0, 8] = True
    correct[:, 4096:, :, :, 0, 1, 19] = True
    answers = np.where(
        correct, truth[None, ..., None, None, None], ~truth[None, ..., None, None, None]
    )

    times = np.zeros((2, 2, 6, 3, 20), np.int64)
    times[:, :, 1] = 16384
    times[:, :, 0, 2, 0] = 16384
    times[0, :, 0, 0, 0] = 16384
    times[1, :, 0, 0, 0] = 8192
    times[:, 0, 0, 1, 0] = 16384
    times[:, 0, 0, 2, 1] = 8192
    times[1, :, 0, 2, 3] = 16384
    times[:, :, 0, 2, 2] = [16384, 8192]
    times[:, :, 0, 0, 8] = 8192
    times[:, :, 0, 1, 19] = 8192
    counts = times.sum(axis=1)
    delta = np.array([[0, 0.5, 0.75, 1, 0.25, 0.5], [0.5, 0.5, 0.75, 0, 0.25, 0.5]])
    interval = np.repeat(delta[..., None], 2, axis=2)
    draw = np.random.default_rng(817902).integers(32, size=(4096, 32))
    left = (draw < 16).mean(axis=1)
    interval[:, 5] = np.quantile(np.minimum(left, 1 - left), [0.025, 0.975])
    by_kind = np.full((2, 8, 3), 4096, np.int64)
    by_kind[1, :, 0] = 2048
    by_kind[:, :, 1] = 2048
    z = {
        "counts": counts,
        "times": times,
        "rate": counts / 32768,
        "byKind": by_kind,
        "kindN": np.full(8, 1024, np.int64),
        "delta": delta,
        "interval": interval,
        "improved": np.array([False, True]),
        "internal": np.array([True, False]),
    }
    return answers, truth, kind, z


class FollowUseCheck(unittest.TestCase):
    def test_separate_gates_and_direct_reselection(self):
        args = fixture()
        out = check(*args)
        self.assertEqual(set(out), {"counts", "interval", "improved", "internal"})
        for name, value in out.items():
            np.testing.assert_array_equal(value, args[-1][name])

    def test_one_stream_does_not_establish_gain(self):
        answers, truth, kind, z = fixture()
        answers[0, :256, :, :, 0, 0, 0] = ~truth[:256]
        z["times"][0, :, 0, 0, 0] -= 512
        z["counts"][0, 0, 0, 0] -= 1024
        z["rate"][0, 0, 0, 0] -= 1 / 32
        z["byKind"][0, :, 0] -= 4 * np.bincount(kind[:256], minlength=8)
        z["delta"][0, 0] = 1 / 32
        draw = np.random.default_rng(817902).integers(32, size=(4096, 32))
        z["interval"][0, 0] = np.quantile((draw == 0).mean(1), [0.025, 0.975])
        self.assertFalse(check(answers, truth, kind, z)["improved"][0])

    def test_corrupted_archive_and_reader_count(self):
        answers, truth, kind, z = fixture()
        for name in ("counts", "byKind", "delta", "interval", "improved", "internal"):
            bad = z[name].copy()
            bad.flat[-1] = int(not bad.flat[-1])
            with self.subTest(key=name), self.assertRaisesRegex(AssertionError, name):
                check(answers, truth, kind, {**z, name: bad})
        with self.assertRaisesRegex(ValueError, "answers"):
            check(answers[..., :19], truth, kind, z)
        with self.assertRaisesRegex(ValueError, "kind"):
            check(answers, truth, kind + 1, z)
