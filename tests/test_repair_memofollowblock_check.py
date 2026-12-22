"""Synthetic checks of single-service, refit and internal follow-up criteria."""

import unittest

import numpy as np
from rtm_repair_memofollowblock_check import check


def fixture():
    rng = np.random.default_rng(410)
    group, kind = divmod(rng.permutation(128), 8)
    target = rng.integers(2, size=(128, 8))
    actions = np.broadcast_to(target[None, :, :, None], (2, 128, 8, 23)).copy()
    actions[:, :, 0, 1:6] ^= 1
    actions[:, np.isin(kind, (2, 3, 6, 7)), :, 6] ^= 1
    actions[:, (kind == 2) & (group % 2 == 1), 0, 8] ^= 1
    actions[1, kind == 2, 0, 9] ^= 1
    # Column ten is perfect, but not a direct competitor. Two real direct
    # methods are complementary in both languages.
    actions[:, :, 0, 11:] ^= 1
    actions[:, group % 8 < 4, 0, 11] ^= 1
    actions[:, group % 8 >= 4, 0, 22] ^= 1
    return actions, target, group, kind, np.ones(2, bool), np.array([True, False])


def archive(args, improved, refit, internal):
    a, target, g, k = args[:4]
    ok = a == target[None, :, :, None]
    wins = ok.all(axis=2)
    grid = wins[:, np.argsort(g * 8 + k)].reshape(2, 16, 8, 23)
    single_family = grid[:, :, 2:6].sum(axis=2)
    single = single_family.sum(axis=1)
    draws = np.random.default_rng(818204).integers(8, size=(4096, 2, 8))
    draws[:, 1] += 8
    weights = np.zeros((4096, 16), np.int64)
    np.add.at(weights, (np.arange(4096)[:, None, None], draws), 1)

    def difference(score):
        rivals = [score[..., i] for i in (8, 9, 1, 3, 2)] + [score[..., 11:].max(-1)]
        return (score[..., 0, None] - np.stack(rivals, axis=-1)) / 64

    effect = difference(weights @ single_family)
    changed = a[..., 0] != a[..., 6]
    return {
        "wins": wins,
        "counts": wins.sum(axis=1),
        "single": single,
        "accuracy": ok.mean(axis=(1, 2)),
        "byKind": grid.sum(axis=1),
        "language": grid.reshape(2, 2, 64, 23).sum(axis=2),
        "gateRates": np.stack(
            (
                changed[:, np.isin(k, (2, 3, 6, 7))].mean((1, 2)),
                (~changed[:, np.isin(k, (0, 1, 4, 5))]).mean((1, 2)),
            ),
            axis=1,
        ),
        "delta": difference(single),
        "interval": np.quantile(effect, [0.025, 0.975], axis=1).transpose(1, 2, 0),
        "improved": np.array(improved),
        "refit": np.array(refit),
        "internal": np.array(internal),
    }


class BlockCheck(unittest.TestCase):
    def test_independent_gates_and_direct_reselection(self):
        args = fixture()
        z = archive(args, [True, False], [False, True], [True, False])
        out = check(*args, z)
        self.assertEqual(
            set(out), {"counts", "single", "interval", "improved", "refit", "internal"}
        )
        np.testing.assert_array_equal(out["single"][:, 8], 56)
        np.testing.assert_array_equal(out["counts"][:, 8], 120)
        np.testing.assert_array_equal(out["single"][:, 0], 64)
        self.assertLess(out["interval"][0, 5, 0], 0.5)
        np.testing.assert_array_equal(z["gateRates"], 1)

    def test_overall_regression_and_ablation_tie(self):
        args = fixture()
        a, _, _, k, _, general = args
        general[:] = True
        a[0, k == 0, 0, 0] ^= 1
        a[1, :, :, 4] = a[1, :, :, 0]
        z = archive(args, [False, True], [False, True], [False, False])
        check(*args, z)

    def test_refit_interval_needs_distributed_gains(self):
        args = fixture()
        a, _, g, _, _, _ = args
        a[0, g == 0, 0, 9] ^= 1
        z = archive(args, [True, False], [False, True], [True, False])
        out = check(*args, z)
        self.assertEqual(out["single"][0, 9], 60)
        self.assertEqual(out["interval"][0, 1, 0], 0)

    def test_detect_tampered_diagnostics_and_controls(self):
        args = fixture()
        z = archive(args, [True, False], [False, True], [True, False])
        for name in ("single", "gateRates", "interval", "refit", "byKind", "delta"):
            bad = z[name].copy()
            bad.flat[0] = int(not bad.flat[0])
            with self.subTest(name=name), self.assertRaisesRegex(AssertionError, name):
                check(*args, {**z, name: bad})
        with self.assertRaisesRegex(ValueError, "23"):
            check(args[0][..., :22], *args[1:], z)
