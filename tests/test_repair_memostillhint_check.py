"""Synthetic checks of weighted-write prioritization and exact budget accounting."""

import unittest

import numpy as np
from rtm_repair_memostillhint_check import check


def reference(gap, one, two, group):
    draws = np.random.default_rng(837404).integers(8, size=(4096, 2, 8))
    freq = np.eye(8, dtype=int)[draws].sum(axis=2).reshape(4096, 16)
    copies = np.vstack((np.ones(256, int), freq[:, group % 16]))
    initial = copies @ one
    diff = two.astype(int) - one

    def read(column, reader):
        idx = np.lexsort((np.arange(256), gap[:, column]))
        end = np.minimum(copies[:, idx].cumsum(axis=1), 64)
        used = np.diff(end, axis=1, prepend=0)
        return initial[:, reader] + used @ diff[idx, reader]

    uniform = initial[:, 0] + 0.25 * (copies @ diff[:, 0])
    counts = np.column_stack(
        [
            read(0, 0),
            uniform,
            *(read(k, 0) for k in range(1, 6)),
            read(3, 1),
            read(4, 2),
            read(5, 3),
            read(0, 1),
        ]
    )
    rivals = np.column_stack(
        (counts[:, 1:7].max(1), counts[:, 7:10].max(1), counts[:, 10])
    )
    leads = (counts[:, 0, None] - rivals) / 256
    ci = np.quantile(leads[1:], (0.025, 0.975), axis=0).T
    ok = (leads[0] >= 0.02) & (ci[:, 0] > 0)
    return {
        "counts": counts[0],
        "delta": leads[0],
        "interval": ci,
        "improved": ok[:2].all(),
        "internal": ok.all(),
    }


def fixture():
    group = np.arange(256) // 8
    useful = np.arange(256) % 4 == 0
    gap = np.tile(useful[:, None], (1, 6)).astype(float)
    gap[:, 0] = ~useful
    one = np.zeros((256, 4), bool)
    two = one.copy()
    two[:, 0] = useful
    return gap, one, two, group


class TestHintCheck(unittest.TestCase):
    def test_repeated_rows_and_stratified_draws(self):
        rng = np.random.default_rng(2333)
        gap = rng.integers(4, size=(256, 6)).astype(float)
        group = rng.permutation(256) % 32
        one = rng.random((256, 4)) < 0.6
        two = rng.random((256, 4)) < 0.7
        expected = reference(gap, one, two, group)
        out = check(gap, one, two, group, expected)
        self.assertEqual(set(out), set(expected))

    def test_same_priority_different_action(self):
        args = fixture()
        _, _, two, _ = args
        out = check(*args, reference(*args))
        self.assertTrue(out["internal"])
        np.testing.assert_array_equal(
            out["counts"], [64, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        )
        two[:, 1] = two[:, 0]
        out = check(*args, reference(*args))
        self.assertTrue(out["improved"])
        self.assertFalse(out["internal"])
        np.testing.assert_array_equal(out["delta"], [48 / 256, 64 / 256, 0])
        two[:, 3] = True
        out = check(*args, reference(*args))
        self.assertFalse(out["improved"])
        self.assertFalse(out["internal"])

    def test_tie_breaking_and_fractional_uniform(self):
        args = fixture()
        gap, _, two, _ = args
        gap.fill(1)
        two.fill(False)
        two[:63] = True
        two[64] = True
        two[65] = True
        out = check(*args, reference(*args))
        np.testing.assert_array_equal(out["counts"], [63, 16.25] + [63] * 9)

    def test_altered_statistics_and_invalid_inputs(self):
        args = fixture()
        z = reference(*args)
        for name in ("counts", "interval", "delta", "improved", "internal"):
            bad = np.array(z[name])
            if bad.dtype.kind == "b":
                bad = ~bad
            else:
                bad.flat[-1] += 0.01
            with self.subTest(name=name), self.assertRaises(AssertionError):
                check(*args, dict(z, **{name: bad}))
        for i, bad in (
            (0, args[0].astype(np.float32)),
            (0, args[0] - 1),
            (0, args[0] + np.inf),
            (1, args[1].astype(int)),
            (2, args[2][:, :3]),
            (3, args[3] % 16),
        ):
            trial = list(args)
            trial[i] = bad
            with self.assertRaises(ValueError):
                check(*trial, z)
