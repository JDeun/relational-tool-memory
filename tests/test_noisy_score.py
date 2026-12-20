"""Synthetic verification of prices, updates and the blinded budget."""

import unittest

import numpy as np
import rtm_noisy_audit as audit
import rtm_noisy_score as score

plan = score.plan


def toy():
    p = np.random.default_rng(589).uniform(size=(3, 2, 2, 2, 48))
    m = plan.policy.plan(p)["mask"]
    v = plan.freeze(p, m)
    y = np.arange(48) % 2
    truth = np.tile([[y, 1 - y], [1 - y, y]], (3, 1, 1, 1))
    reply = np.where(m[..., None, :], np.arange(2)[:, None], 2)
    e = (p - truth[:, None, None, :, 0, :]) ** 2
    before = 0.1875 + 0.25 * e
    return v, {
        "truth": truth,
        "reply": reply,
        "before": before.mean((-1, -2)),
        "post": np.where(m, e + 0.04, before).mean((-1, -2)),
    }


class TestNoisy(unittest.TestCase):
    def test_reliability_limit(self):
        rhs = plan.THRESHOLD
        post, gain = plan.posterior(np.array([0.0, rhs - 1e-7, rhs, rhs + 1e-7, 0.5]))
        self.assertGreater(gain[1], 0.04)
        self.assertAlmostEqual(gain[2], 0.04, places=14)
        self.assertLess(gain[3], 0.04)
        np.testing.assert_array_equal(post[0], [0, 1])
        np.testing.assert_array_equal(post[-1], [0.25, 0.25])
        np.testing.assert_array_equal(gain[[0, -1]], [0.1875, 0.0])
        with self.assertRaises(ValueError):
            plan.posterior(np.array([np.nan]))

    def test_stale_history_and_available_reports(self):
        v, events = toy()
        m = v["mask"]
        self.assertFalse(m[4, 2:].any())
        self.assertTrue(m[4, 0].any())
        np.testing.assert_array_equal(m[3], m[1])
        for i in range(5):
            np.testing.assert_array_equal(
                m[i], np.broadcast_to(m[i, :, :1], m[i].shape)
            )
            for reply in v["prediction"]:
                np.testing.assert_array_equal(
                    reply[i], np.broadcast_to(reply[i, :, :1], reply[i].shape)
                )
        np.testing.assert_allclose(v["weights"].sum(1), 1 / 6)
        out = score.losses(v, events)
        err = audit.verify(v["prob"], m, v["rate"], out["tool"], events["truth"])
        self.assertLess(err, 1e-12)
        np.testing.assert_array_equal(out["direct"].shape, (2, 6, 2))
        self.assertTrue((out["count"] <= 12 + 1e-12).all())
        self.assertTrue(np.diff(v["rate"][4, :, 0]).min() > 0)
        events["reply"].fill(2)
        with self.assertRaises(AssertionError):
            score.losses(v, events)

    def test_unbought_and_overspend(self):
        v, events = toy()
        v["mask"][0] = True
        with self.assertRaises(ValueError):
            score.losses(v, events)
        with self.assertRaises(ValueError):
            plan.freeze(v["prob"], ~v["original"])
