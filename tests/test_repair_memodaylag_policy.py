"""Observe only two-step-old audits and preserve query budgets."""

import unittest

import numpy as np
import rtm_repair_memodaylag_math as check
import rtm_repair_memodaylag_policy as policy


class TestDelay(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(166)
        shape = (2, 128, 64, 8)
        self.x = {
            "count": rng.integers(17, size=shape),
            "prior": rng.integers(2, size=(*shape, 2)),
            "current": rng.integers(2, size=(*shape, 2)),
        }
        self.damaged = rng.random(shape) < 0.3
        self.slot = rng.integers(8, size=(128, 64))

    def run_policy(self, damaged):
        return policy.select(
            self.x, policy.release(self.x["count"], damaged, self.slot)
        )

    def test_posterior_and_schedule(self):
        out = self.run_policy(self.damaged)
        for k, v in zip(
            ("posterior", "window"),
            check.track(self.x["count"], self.damaged, self.slot),
            strict=True,
        ):
            np.testing.assert_allclose(out[k], v, atol=1e-12, rtol=0)
        self.assertTrue(np.all(out["mask"][:5].sum(-1) == 2))
        self.assertFalse(out["mask"][5].any())

    def test_feedback_from_current_and_next_is_inaccessible(self):
        out = self.run_policy(self.damaged)
        changed = self.damaged.copy()
        changed[:, :, 24:] = ~changed[:, :, 24:]
        after = self.run_policy(changed)
        np.testing.assert_array_equal(
            out["mask"][:, :, :, :26], after["mask"][:, :, :, :26]
        )
        np.testing.assert_array_equal(
            out["posterior"][:, :, :26], after["posterior"][:, :, :26]
        )
        self.assertTrue(
            np.any(out["posterior"][:, :, 26] != after["posterior"][:, :, 26])
        )

    def test_skips_unverified_requests(self):
        mask = np.arange(8) == self.slot[None, :, :, None]
        before = self.run_policy(self.damaged)
        after = self.run_policy(self.damaged ^ ~mask)
        for k, v in before.items():
            np.testing.assert_array_equal(v, after[k])
