"""Audit payoff sign, prefix invariance, verified locations and decoding."""

import unittest

import numpy as np
import rtm_carry_delivery_withdrawal_policy as model
import rtm_carry_delivery_withdrawal_trial as trial
import torch

data = model.data
run = data.run


class WithdrawalTests(unittest.TestCase):
    def test_payoff_identity(self):
        rng = np.random.default_rng(1997)
        a = rng.uniform(size=(9, 13, 64))
        a[:, 0, :] = 0.25
        a[3, 1, :] = a[4, 1, :] = 0
        sel, values = data.extremes(a)
        self.assertTrue((sel[0] == 0).all())
        self.assertTrue((sel[1, :, 0] == 3).all())
        prob = torch.from_numpy(np.concatenate([a[0, ..., None], values], axis=-1))
        for y in (0, 1):
            gold = torch.full(prob.shape[:-1], float(y))
            label, d = model.target(prob, gold)
            loss = (prob - y) ** 2
            torch.testing.assert_close(2 * d * label, loss[..., :1] - loss[..., 1:])
            k = model.choose(prob, label)
            np.testing.assert_allclose(
                loss.gather(-1, k[..., None])[..., 0].numpy(),
                ((a - y) ** 2).min(0),
                rtol=0,
                atol=1e-10,
            )
            self.assertFalse(model.choose(prob, torch.zeros_like(label)).any())

    def test_prefix_and_protected_location(self):
        rng = np.random.default_rng(41)
        ts = np.arange(2, 64, 8)
        count = sum(2 ** (ts <= t).sum() for t in range(64))
        values = np.vstack([rng.normal(size=count), rng.uniform(size=count)])
        base = {
            "steps": ts[None],
            "offsets": np.array([0, count]),
            "original": np.array([13]),
        }
        base["predictions"] = run.integrate(values, base["steps"], run.priors())
        p, _ = data.data.study.conditional(
            values, base["steps"], base["predictions"][-1]
        )
        den = data.old.evidence(values, base["steps"], p)
        choices = np.zeros((1, 2, 1, 256), int)
        choices[:, 0] = 1
        pred = data.old.forecasts(base, p, den, choices, 0)
        np.testing.assert_array_equal(pred[0], pred[1])
        np.testing.assert_array_equal(
            pred[:, :, : ts[1]],
            np.broadcast_to(pred[0, :, : ts[1]], pred[:, :, : ts[1]].shape),
        )
        x, sel, prob = data.rows(base, values, den, choices, 0, run.IDS, pred)
        self.assertFalse((sel == 1).any())
        for j, t in enumerate(ts):
            for a in (x, sel, prob):
                np.testing.assert_array_equal(a[:, :t], a[run.IDS ^ (1 << j), :t])
        # Change the hidden original and its unverified error together.
        # Received bits and the single verified response must suffice.
        base["original"][0] ^= 2
        changed = data.old.forecasts(base, p, den, choices, 0)
        flips = run.IDS ^ 2
        alt = data.rows(base, values, den, choices, 0, flips, changed[:, flips])
        for a, b in zip((x, sel, prob), alt, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_gates(self):
        cost = np.full((7, 128, 64), 0.19)
        cost[0] = 0.18
        raw = cost.copy()
        mask = {
            k: np.ones((128, 64), bool)
            for k in (*trial.trial.PROTECT, "unmatched", "all")
        }

        def check():
            return trial.grade(cost, raw, mask, np.ones((5, 128)))

        self.assertTrue(check()["pass"])
        cost[1] = 0.1804
        self.assertFalse(check()["gates"]["margin"])
        self.assertTrue(check()["gates"]["paired"])
        cost[1] = 0.18
        self.assertFalse(check()["gates"]["paired"])
        raw[0] = 0.191
        self.assertFalse(check()["gates"]["original"])
        mask["unmatched"][:] = False
        self.assertFalse(check()["gates"]["protected"])
