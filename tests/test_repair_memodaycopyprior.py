"""Synthetic checks for inferring copy dependence from earlier duplicate reads."""

import unittest

import numpy as np
import rtm_repair_memodaycopyprior_data as m
from rtm_repair_memodaycopyprior_kernel import estimate, history_weight
from rtm_repair_memodaycopyprior_measure import measure
from rtm_repair_memodaycopyprior_policy import policy
from rtm_repair_memodaycopyprior_score import evaluate


class CopyPrior(unittest.TestCase):
    def setUp(self):
        route = np.arange(64, dtype=np.int32).reshape(32, 2)
        self.bank = m.generate(route, seed=43, count=3)

    def test_old_state_and_matched_worlds(self):
        bank = self.bank
        code = bank["keys"] == bank["route"][:, 1, None]
        selected = (code * bank["actions"]).sum(-1)
        np.testing.assert_array_equal(
            bank["old"], np.where(selected.sum(1) >= 16, 1, -1)
        )
        cache = bank["cache"]
        first = cache[..., 0, :]
        np.testing.assert_array_equal(
            first, np.broadcast_to(first[:, :1, :1], first.shape)
        )
        np.testing.assert_array_equal(cache[:, 3, :, 0], cache[:, 3, :, 1])
        np.testing.assert_array_equal(bank["rho"][:, :2].sum(1), 1)

    def test_singletons_and_ties(self):
        old = self.bank["old"][0]
        site = np.arange(8)
        reply = old[site].copy()
        reply[::2] *= -1
        p = estimate(self.bank["history"][0], old, site, np.zeros(8, np.int8), reply)
        expected = np.full_like(p, 13 / 64)
        expected[:, :8:2] = 0.5
        expected[:, 1:8:2] = 3 / 158
        np.testing.assert_allclose(p, expected, atol=1e-15, rtol=0)
        self.assertFalse((p > 0.5).any())

    def test_history_and_repeats(self):
        self.assertTrue((np.diff([history_weight(i) for i in range(33)]) < 0).all())
        old = self.bank["old"][0]
        site = np.arange(4).repeat(2)
        copy = np.tile([0, 1], 4)
        reply = -old[site]
        agree = np.ones((32, 2), np.int8)
        differ = agree.copy()
        differ[:, 1] *= -1
        p = estimate(agree, old, site, copy, reply)
        q = estimate(differ, old, site, copy, reply)
        np.testing.assert_array_equal(p[:3], q[:3])
        self.assertFalse(np.allclose(p[3], q[3]))
        for a in (p, q):
            self.assertTrue((a[4] >= np.minimum(a[2], a[3]) - 1e-14).all())
            self.assertTrue((a[4] <= np.maximum(a[2], a[3]) + 1e-14).all())
        np.testing.assert_array_equal(estimate(-agree, -old, site, copy, -reply), p)
        reply[1::2] *= -1
        changed = estimate(agree, old, site, copy, reply)
        np.testing.assert_array_equal(p[1], changed[1])
        self.assertFalse(np.allclose(p[0], changed[0]))
        with self.assertRaises(ValueError):
            estimate(agree, old, site, 1 - copy, reply)

    def test_sqlite_replay_and_correction(self):
        bank = self.bank
        raw = measure(bank)
        for k in ("site", "copy", "reply", "prob"):
            np.testing.assert_array_equal(raw[k][:, :, :, :2], raw[k][:, :, :, 2:])
        for idx in np.ndindex(3, 5, 2, 4):
            i, world, twin, phase = idx
            site, copy = raw["site"][idx], raw["copy"][idx]
            self.assertEqual(len(set(zip(site, copy, strict=True))), 8)
            expected = (
                bank["cache"][i, world, twin, copy, site]
                if phase % 2
                else bank["truth"][i, twin, site]
            )
            np.testing.assert_array_equal(raw["reply"][idx], expected)
        p, _ = policy(
            bank["history"], bank["old"], raw["site"], raw["copy"], raw["reply"]
        )
        np.testing.assert_array_equal(p, raw["prob"])
        score = evaluate(bank, raw)
        self.assertTrue(score["restored"])
        loss = score["loss"]
        np.testing.assert_allclose(
            score["main"], ((3 * loss[:, 0] + loss[:, 1]) / 4).mean(0)
        )

    def test_saved_verification(self):
        self.assertTrue(m.read(9467)["reproduced"])
