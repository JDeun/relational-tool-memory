"""Independent reconstruction and blind second-view selection tests."""

import unittest

import numpy as np
import rtm_repair_memodaystop_policy as policy
from rtm_repair_memodaystop_recount import check
from rtm_repair_memodaystop_score import arrival, economy, split
from rtm_repair_memodaystop_verify import accounting, queues
from test_repair_memodayselect_recount import panel


class DayStop(unittest.TestCase):
    def setUp(self):
        raw, pairs, signs = panel()
        rng = np.random.default_rng(861801)
        u = rng.normal(size=(3, 11, 256, 2))
        u[:, :, :8] = -1
        u[:, :, 8:16, 0] = [-2, -5, 0.30, 0.30, -2, -2, -1, np.nextafter(0.3, 1.0)]
        u[:, :, 16:24, 0] = 0.31
        u[:, 2, :8, 0] = 0.40
        direct = rng.normal(size=256)
        first, second = policy.readers(raw, signs)
        day, mask = policy.decisions(
            first, second, raw["off"], raw["values"], pairs, u, direct
        )
        raw["selected"] = mask[:, 0].copy()
        order = raw["timedOrder"].ravel()
        raw["timedPred"] = np.stack(
            [day[0, k, np.arange(256), order].reshape(32, 8) for k in (0, 25, 22, 24)],
            axis=1,
        )
        raw["timedMask"] = np.stack(
            [mask[0, k].reshape(32, 8) for k in (0, 25, 22, 24)], axis=1
        )
        self.inputs = (raw, pairs, signs, u, direct)
        self.pred, self.mask, self.first = day, mask, first
        self.target = pairs.T[rng.integers(2, size=256)]

    def test_ties_and_signed_gains(self):
        out = check(*self.inputs)
        for k, v in (("prediction", self.pred), ("mask", self.mask)):
            np.testing.assert_array_equal(out[k], v, strict=True)
        self.assertFalse(out["mismatch"].any())
        np.testing.assert_array_equal(np.nonzero(self.mask[0, 0, :24])[0], [15, 16, 17])
        self.assertFalse(self.mask[:, [1, 11, 22]].any())
        self.assertTrue(self.mask[:, [16, 17]].all())
        self.inputs[0]["timedMask"][2, 3, 1] ^= True
        self.assertEqual(check(*self.inputs)["mismatch"][1, 3], 1)

    def test_no_access_to_unrequested_views(self):
        raw = self.inputs[0]
        for arm, index in ((0, 0), (10, 2), (18, 5), (19, 1)):
            raw["dual"][:, index][~self.mask[:, arm]] *= -1
        out = check(*self.inputs)
        np.testing.assert_array_equal(out["mask"], self.mask)
        subset = [0, 10, 14, 18, 19, 22]
        np.testing.assert_array_equal(
            out["prediction"][:, subset], self.pred[:, subset]
        )

    def test_alternative_queues_and_net_change(self):
        u = self.inputs[3]
        np.testing.assert_allclose(
            arrival(self.first, u, self.pred, self.target),
            queues(u, self.pred, self.target),
            atol=1e-13,
        )
        args = (self.pred, self.mask, u, self.target)
        f = split(*args)
        for k, v in accounting(*args).items():
            np.testing.assert_allclose(f[k], v, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(f["bucketSize"].sum(-1), np.full(3, 256))
        np.testing.assert_array_equal(f["batches"].sum(-1), np.full(3, 32))

    def test_identical_budgets_for_controls(self):
        count = self.mask.reshape(3, 26, 32, 8).sum(-1)
        for i in (*range(2, 11), 12, 13, 14, 15, 18, 19, 20, 21, 23):
            np.testing.assert_array_equal(count[:, 0], count[:, i])
        np.testing.assert_array_equal(count[:, 24], np.full((3, 32), 2))
        np.testing.assert_array_equal(count[0, [0, 25], 0], [0, 2])
        for i in (12, 13, 14, 20, 23):
            np.testing.assert_array_equal(self.mask[:, i], self.mask[:, 0])

    def test_savings_gate_requires_all_conditions(self):
        s = {
            "nonInferior": np.ones(2, bool),
            "cost_valid": np.ones((2, 4), bool),
            "rechecked": np.full((2, 3, 26), 64),
        }
        s["rechecked"][:, :, 0] = 51
        for key in ("cost_wallSum", "cost_joulesPerCorrect"):
            s[key] = np.array(
                [[95.0, 100.0, 100.0, 100.0], [94.0, 100.0, 100.0, 100.0]]
            )
        np.testing.assert_array_equal(economy(s), [True, True])
        for k, index, x in (
            ("cost_valid", (0, 3), False),
            ("cost_wallSum", (0, 0), 96),
            ("cost_joulesPerCorrect", (0, 0), 96),
            ("rechecked", (0, 0, 0), 52),
            ("nonInferior", 0, False),
        ):
            before = s[k][index]
            s[k][index] = x
            np.testing.assert_array_equal(economy(s), [False, True])
            s[k][index] = before
