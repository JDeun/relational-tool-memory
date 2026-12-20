"""Synthetic control and policy checks for R5906 and R5907."""

import unittest

import numpy as np
import rtm_direction_score as score

plan = score.plan


def sample(seed):
    rng = np.random.default_rng(seed)
    raw = {
        "logits": rng.normal(size=(3, 224, 2)),
        "signal": rng.normal(size=224),
        "lengths": np.full(224, 4),
        "counts": np.tile([2, 0], (224, 1)),
        "margins": np.tile([0.1, 0.2, 0.0, 0.0], 224),
        "lastH": rng.normal(size=(224, 4)),
        "directions": rng.normal(size=(17, 4)),
    }
    order = plan.base.data.prior.old.orders()[1]
    fold = np.minimum(order // 8, 16)
    s = plan.p.pred.cal.balanced(plan.p.pred.ridge.grouped(raw["signal"], order))
    old = plan.base.estimate(raw, s)
    ext = plan.nonlinear.prepare(raw, old)
    raw["logits"][[0, 2]] *= 2.0
    return raw, fold, s, old, ext


def fake():
    rows = []
    for seed in (27, 32):
        x, fold, s, old, ex = sample(seed)
        rows.append(plan.prepare(x, s, fold, old, ex))
    v = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    mask = v["mask"].reshape(-1, 2, 48)
    reply = np.where(mask[:, :, None, :], np.arange(2)[:, None], 2)
    y = np.arange(48) % 2
    truth = np.array([[y, 1 - y], [1 - y, y]])
    return v, {"truth": truth, "reply": reply}


class Control(unittest.TestCase):
    def test_cosine_uses_display_folds_before_difference(self):
        x, fold, *_ = sample(2)
        display = plan.base.data.prior.old.orders()[1].argsort().reshape(-1, 2)
        wanted = []
        for a, b in display:
            row = []
            for i in [a, b]:
                u = x["lastH"][i]
                d = x["directions"][fold[i]]
                row.append(np.dot(u, d) / (np.linalg.norm(u) * np.linalg.norm(d)))
            wanted.append((row[0] - row[1]) / 2)
        np.testing.assert_allclose(plan.features(x, fold)[1], wanted, atol=1e-14)
        x["lastH"][0] = 0
        with self.assertRaises(ValueError):
            plan.features(x, fold)

    def test_neutral_cost_and_repeated_controls(self):
        v, events = fake()
        raw = score.aggregate(v, events)
        np.testing.assert_allclose(raw["post"][:, 0, 4], 0.25)
        np.testing.assert_allclose(raw["post"][:, 1, 4], 0.26)
        self.assertTrue((raw["meanAbsShift"][:, 1] == 0).all())
        self.assertFalse(raw["changed"][:, :, 1].any())
        self.assertFalse(raw["passes"][:, :, 0].any())
        self.assertTrue(
            (raw["oracle_gain"][:, 0, 2] >= raw["oracle_gain"][:, 0, 1]).all()
        )
        self.assertTrue((raw["count"] <= 12).all())
        np.testing.assert_array_equal(raw["count"][:, 1], 12)

    def test_reject_unplanned_inspection_and_unpaid_result(self):
        v, events = fake()
        events["reply"][4, 0, 0, 0] = 0
        with self.assertRaises(ValueError):
            score.aggregate(v, events)
        v["mask"][0, 0, 4, 0, 0] = True
        with self.assertRaises(AssertionError):
            score.check(v)
