"""The discount, endpoints and abstentions are fixed before target scoring."""

import unittest

import numpy as np
import rtm_discount_score as score
from test_noisy_score import toy


class Discount(unittest.TestCase):
    def test_endpoint_replay_and_worst_case_selection(self):
        v, events = toy()
        first = score.old.losses(v, events)
        plans = score.plan.freeze(v)
        raw = score.losses(plans, {**first, **events})
        regret = plans["regret"].max(axis=0)
        np.testing.assert_array_equal(regret.argmin(0), plans["selected"][-1])
        np.testing.assert_array_equal(raw["excess"][0, 2], 0)
        np.testing.assert_array_equal(raw["excess"][1, 0], 0)
        self.assertTrue((raw["count"] <= 12 + 1e-12).all())
        for index in np.ndindex(3, 2, 2):
            sel = plans["selected"][-1][index]
            r = plans["rate"][(3, slice(None), *index)]
            np.testing.assert_allclose(
                r, (1 - sel / 100) * v["rate"][2, :, 0] + sel / 100 * v["rate"][4, :, 0]
            )
            for z in (0, 0.1, 0.3, 0.5, 0.7, 0.8, 1):
                values = plans["benefit"][(slice(None), slice(None), *index)]
                mixed = z * values[0] + (1 - z) * values[1]
                self.assertLessEqual(
                    mixed.max() - mixed[sel], regret[(sel, *index)] + 1e-12
                )

    def test_tie_and_changed_budget(self):
        p = np.full((3, 2, 2, 2, 48), 0.5)
        m = np.zeros_like(p, dtype=bool)
        _, b = score.plan.benefits(p, m)
        np.testing.assert_array_equal(b, 0.0)
        with self.assertRaises(ValueError):
            score.plan.benefits(p, ~m)

    def test_no_info_from_unobserved_reports(self):
        v, events = toy()
        frozen = score.plan.freeze(v)
        base = score.old.losses(v, events)
        absent = ~frozen["mask"]
        np.testing.assert_array_equal(
            frozen["prediction"][0][absent], frozen["prediction"][1][absent]
        )
        frozen["mask"][0] = True
        with self.assertRaises(ValueError):
            score.losses(frozen, {**events, **base})
