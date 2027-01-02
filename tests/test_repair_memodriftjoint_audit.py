"""Synthetic checks of paired decisions and the active-after comparison."""

import unittest

import numpy as np
import rtm_repair_memodriftjoint_audit as audit
from test_repair_memodriftpair_verify import fixture as pair_fixture


def fixture():
    d, y, _ = pair_fixture()
    # Only one model benefits from differencing. An equal positive bias for
    # unequal answers breaks independent signs while preserving their order.
    y["neural"][0, :, 1:3, :, 0] += 0.6
    y["amount"][0, :, 1:3, :, 0] = 7
    # Two direct competitors win on complementary subsets of providers.
    y["binding"][..., 9] = -1
    y["amount"][..., 18] = y["amount"][:, :, :, ::-1, 9]
    added = np.full((2, 32, 4, 2, 8), 6)
    added[:, :, 1:3, 1] = 7
    added[..., 0] = d["target"]
    table = np.concatenate((y["amount"], added), axis=-1)
    truth = np.tile(np.arange(4), (128, 6))
    paths = np.zeros((2, 128, 24, 4), int)
    paths[0, ..., 3] = 3 - truth
    paths[1, ..., 3] = truth
    counts = np.zeros((2, 27), int)
    counts[1, 0] = 32
    counts[:, 9:19] = 16
    counts[:, 19] = 32
    rate = np.full((2, 2, 27), 0.25)
    rate[:, 0, 0] = 0
    rate[:, 1, 0] = (0.5, 1)
    rate[:, 1, 9:19] = 0.75
    rate[:, 0, 19] = 0
    rate[:, 1, 19] = 1
    rate[:, :, 20:] = 0.5
    delta = np.array([[0.5, 0.75, 0.5, 0.5, 0.25, 0.5, 0.5]] * 2)
    delta[1, 0] = 0
    interval = np.repeat(delta[..., None], 2, axis=-1)
    draws = np.random.default_rng(811902).integers(32, size=(4096, 32))
    odd = (draws % 2).mean(axis=1)
    interval[:, 4] = np.quantile(np.minimum(odd, 1 - odd) / 2, [0.025, 0.975])
    z = {
        "truth": truth,
        "counts": counts,
        "rate": rate,
        "delta": delta,
        "interval": interval,
        "improved": np.array([True, False]),
        "internal": np.array([True, False]),
    }
    return d, y, {"table": table, "paths": paths}, z


class JointAuditTest(unittest.TestCase):
    def test_ties_reselection_and_wrong_states(self):
        d, y, h, z = fixture()
        result = audit.verify(d, y, h, z)
        self.assertEqual(set(result), set(z) - {"truth"})
        for name, x in result.items():
            np.testing.assert_array_equal(x, z[name])

    def test_ablation_needs_only_point_difference(self):
        d, _, h, z = fixture()
        table = h["table"]
        table[0, 1:, :, :, 22] = d["target"][1:]
        result = audit._grade(table, d["target"], h["paths"], z["truth"])
        self.assertEqual(result["interval"][0, 5, 0], 0)
        self.assertTrue(result["internal"][0])
        table[0, 0, :, :, 22] = d["target"][0]
        result = audit._grade(table, d["target"], h["paths"], z["truth"])
        self.assertTrue(result["improved"][0])
        self.assertFalse(result["internal"][0])

    def test_reject_corruption(self):
        d, y, h, z = fixture()
        for source, key in (
            (h, "table"),
            (y, "amount"),
            (z, "interval"),
            (z, "internal"),
        ):
            old = source[key].copy()
            source[key].flat[-1] = int(not old.flat[-1])
            with self.subTest(key=key), self.assertRaisesRegex(AssertionError, key):
                audit.verify(d, y, h, z)
            source[key] = old
        z["truth"][0, 0] = -1
        with self.assertRaisesRegex(ValueError, "truth"):
            audit.verify(d, y, h, z)
