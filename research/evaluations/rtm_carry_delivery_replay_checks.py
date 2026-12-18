"""Test R2002–2005 without consulting the development labels."""

import unittest

import numpy as np
import rtm_carry_delivery_replay_difference as diff
import rtm_carry_delivery_withdrawal_range as bound

trial = diff.trial
train = trial.train
src = train.source
data = train.data
run = data.run


class ReplayTests(unittest.TestCase):
    def test_same_prefix(self):
        ts = np.arange(1, 64, 8)
        count = sum(2 ** (ts <= t).sum() for t in range(64))
        rng = np.random.default_rng(2002)
        values = np.vstack([rng.normal(size=count), rng.uniform(size=count)])
        base = {
            "steps": ts[None],
            "original": np.array([189]),
            "offsets": np.array([0, count]),
        }
        base["predictions"] = run.integrate(values, base["steps"], run.priors())
        p, _ = data.data.study.conditional(
            values, base["steps"], base["predictions"][-1]
        )
        den = data.old.evidence(values, base["steps"], p)
        choices = np.zeros((1, 2, 1, 256), np.uint8)
        choices[0, 0] = 3
        choices[0, 1] = 2
        pred = src.replay(base, p, den, choices, 0)
        np.testing.assert_array_equal(pred[0], pred[3])
        x, sel, prob = data.rows(base, values, den, choices, 0, run.IDS, pred)
        for j, t in enumerate(ts):
            for a in (x, sel, prob):
                np.testing.assert_array_equal(a[:, :t], a[run.IDS ^ (1 << j), :t])
        self.assertFalse((sel == 3).any())
        base["original"][0] ^= 1
        alt = src.replay(base, p, den, choices, 0)
        flips = run.IDS ^ 1
        other = data.rows(base, values, den, choices, 0, flips, alt[:, flips])
        for a, b in zip((x, sel, prob), other, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_decoding(self):
        p = np.array([[0.3, 0.1, 0.6], [0.4, 0.4, 0.9]])
        loc = np.array([[7, 1], [0, 2]], int)
        choice = np.array([[1, 0], [2, 2]])
        v, j = trial.decode(p, loc, choice)
        np.testing.assert_array_equal(v, [[0.1, 0.4], [0.6, 0.9]])
        np.testing.assert_array_equal(j, [[7, 0], [1, 2]])
        choice[0, 1] = 1
        with self.assertRaises(AssertionError):
            trial.decode(p, loc, choice)

    def test_registration(self):
        self.assertEqual(trial.NAMES[trial.MAIN], "replay_soft_internal")
        self.assertEqual(trial.ORDER[-1], 24)
        self.assertEqual(sorted(trial.ORDER), list(range(25)))
        cost = np.full((25, 128, 64), 0.2)
        cost[trial.MAIN] = 0.19
        mask = {
            k: np.ones((128, 64), bool)
            for k in ("all", "unmatched", *trial.prior.trial.PROTECT)
        }
        draws = np.ones((5, 128))
        result = trial.score(cost, cost, mask, draws)
        self.assertEqual(len(result["gains"]), 24)
        self.assertTrue(result["pass"])
        cost[0] = 0.18
        self.assertFalse(trial.score(cost, cost, mask, draws)["pass"])
        self.assertEqual(len(trial.prior.NAMES), 7)
        c = np.zeros(25)
        c[[0, 6, 12, 18]] = [5, 4, 9, 6]
        self.assertEqual([a[0] for a in diff.contrasts(c)], [1, 3, 2])

    def test_contributions(self):
        sel = np.zeros((2, 384, 9, 64), np.uint8)
        loss = np.ones_like(sel, float)
        sel[0, :, 0] = 8
        sel[0, :, 1] = 1
        loss[0, :, :2] = 0
        paths = np.zeros((384, 9), int)
        paths[:, 0] = 128
        result = diff.by_status(sel, loss, paths, data.WEIGHT)
        for k, w in (("wrong", 0.5), ("correct", 1 / 16)):
            for a in result[k]:
                np.testing.assert_array_equal(a[0], w)
                np.testing.assert_array_equal(a[1], 0)

    def test_tied_threshold(self):
        self.assertEqual(
            bound.threshold(np.array([2, 2, 1]), np.array([2, -3, 1])), 0.0
        )
