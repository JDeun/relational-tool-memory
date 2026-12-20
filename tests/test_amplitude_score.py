"""Synthetic comparisons. Choosing a branch must precede pairing the displays."""

import unittest

import numpy as np
import rtm_amplitude_score as score
from test_direction_score import sample

plan = score.plan


def make(seed, choose):
    x, fold, s, old, ext = sample(seed)
    initial = plan.prev.prepare(x, s, fold, old, ext)
    lo = x["logits"]
    hi = lo.copy()
    hi[[0, 2]] = 4 * hi[[0, 2]] - 3 * lo[1]
    t, c = plan.gate.signals(x, fold)
    return plan.prepare(lo, hi, choose, t, c, initial)


class Controls(unittest.TestCase):
    def test_always_or_never(self):
        for flag, high, low in ((True, 1, 4), (False, 5, 5)):
            v = make(0, np.full(224, flag))
            for k in ("prob", "scale", "score"):
                np.testing.assert_array_equal(v[k][0], v[k][high])
                np.testing.assert_array_equal(v[k][3], v[k][low])

    def test_scaled_arms_and_policy_integrity(self):
        rows = [make(i, np.arange(224) % 2 == i) for i in range(2)]
        v = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
        m = v["mask"].reshape(-1, 2, 48)
        reply = np.where(m[:, :, None, :], np.arange(2)[:, None], 2)
        y = np.arange(48) % 2
        events = {"reply": reply, "truth": np.array([[y, 1 - y], [1 - y, y]])}
        raw = score.aggregate(v, events)
        np.testing.assert_allclose(raw["post"][:, 0, 8], 0.25)
        np.testing.assert_allclose(raw["post"][:, 1, 8], 0.26)
        np.testing.assert_array_equal(raw["gateCount"].sum(1), 48)
        np.testing.assert_allclose(
            raw["scoreShift"][:, 0], 4 * raw["scoreShift"][:, 3], atol=1e-12
        )
        np.testing.assert_array_equal(raw["scoreCorrected"][:, 5], 0)
        v["mask"][1, 0, 8, 0, 0] = True
        with self.assertRaises(AssertionError):
            score.validate(v)
