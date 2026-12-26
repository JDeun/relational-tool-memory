"""Independent reconstruction and blind second-view selection tests."""

import unittest

import numpy as np
import rtm_repair_memodaygain_policy as policy
from rtm_repair_memodaygain_recount import check
from rtm_repair_memodaygain_score import arrival, flips, uniform
from rtm_repair_memodaygain_verify import queues, uniform_pairs
from test_repair_memodayselect_recount import panel


class DayGain(unittest.TestCase):
    def setUp(self):
        raw, pairs, signs = panel()
        rng = np.random.default_rng(860401)
        u = rng.normal(size=(3, 11, 256, 2))
        u[:, :, :8] = -1
        u[:, :, 8:16, 0] = [-2, -5, -4, -3, -2, -2, -1, -1]
        direct = rng.normal(size=256)
        first, second = policy.readers(raw, signs)
        day, mask = policy.decisions(
            first, second, raw["off"], raw["values"], pairs, u, direct
        )
        raw["selected"] = mask[:, 0].copy()
        order = raw["timedOrder"].ravel()
        raw["timedPred"] = np.stack(
            [day[0, k, np.arange(256), order].reshape(32, 8) for k in (0, 10, 17, 24)],
            axis=1,
        )
        raw["timedMask"] = np.stack(
            [mask[0, k].reshape(32, 8) for k in (0, 10, 17, 24)], axis=1
        )
        self.inputs = (raw, pairs, signs, u, direct)
        self.pred, self.mask, self.first = day, mask, first
        self.target = pairs.T[rng.integers(2, size=256)]

    def test_two_reversals_need_two_slots(self):
        pred = np.zeros((1, 3, 17, 256, 32), dtype=np.int8)
        target = np.ones((256, 32), dtype=np.int8)
        pred[:, :, 16] = 1
        for perm, p in (
            (np.arange(256), 1 / 28),
            (np.arange(256).reshape(8, 32).T.ravel(), 1 / 16),
        ):
            np.testing.assert_allclose(uniform(pred, target, perm), [[0.25, p]])
            np.testing.assert_allclose(uniform_pairs(pred, target, perm), [p])

    def test_ties_and_signed_gains(self):
        out = check(*self.inputs)
        for k, v in (("prediction", self.pred), ("mask", self.mask)):
            np.testing.assert_array_equal(out[k], v, strict=True)
        self.assertFalse(out["mismatch"].any())
        np.testing.assert_array_equal(
            np.nonzero(self.mask[0, 0, :16])[0], [0, 1, 14, 15]
        )
        self.assertFalse(self.mask[:, [1, 11, 22, 25]].any())
        self.assertTrue(self.mask[:, [16, 17, 24]].all())
        self.inputs[0]["timedMask"][2, 3, 1] = False
        self.assertEqual(check(*self.inputs)["mismatch"][1, 3], 1)

    def test_no_access_to_unrequested_views(self):
        raw = self.inputs[0]
        for arm, index in ((0, 0), (10, 2), (18, 5), (19, 1)):
            raw["dual"][:, index][~self.mask[:, arm]] *= -1
        out = check(*self.inputs)
        np.testing.assert_array_equal(out["mask"], self.mask)
        subset = [0, 10, 14, 18, 19, 22, 25]
        np.testing.assert_array_equal(
            out["prediction"][:, subset], self.pred[:, subset]
        )

    def test_alternative_queues_and_net_change(self):
        args = (self.first, self.inputs[3], self.pred, self.target)
        np.testing.assert_array_equal(arrival(*args), queues(*args))
        f = flips(self.pred, self.target)
        np.testing.assert_array_equal(
            f["fixed"] - f["broken"], f["singleWrong"] - f["finalWrong"]
        )
