"""R5830. Independently enumerate the ten shared-check and shrinkage choices."""

import unittest
from math import sqrt

import numpy as np
import rtm_failure_log_budget as m
import rtm_failure_log_mixture as mixture
from test_regex_alert_ceiling import _risks

LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)


def _costs(prior, c, row):
    """Score each forecast's chosen item tests under the candidate and the null."""
    initial = prior[row]
    baseline = _risks(initial, initial).min(axis=1).mean()
    post = c["posterior"][row]
    options = []
    for buy in (False, True):
        branches = (
            (("yes", post, 0.5), ("no", 1 - post, 0.5))
            if buy
            else (("mixed", 1.0, 1.0),)
        )
        for w in LEVELS:
            expected = null = 0.04 / 8 if buy else 0.0
            for key, chance, null_chance in branches:
                law = c[key][row]
                forecast = initial + w * (law - initial)
                action = _risks(forecast, forecast).argmin(axis=1)
                expected += chance * _risks(law, forecast)[np.arange(8), action].mean()
                null += (
                    null_chance * _risks(initial, forecast)[np.arange(8), action].mean()
                )
            options.append((expected, null - baseline, buy, w))
    return options


def _sample():
    rng = np.random.default_rng(841)
    prior = rng.dirichlet([0.8, 1.2, 0.9], size=(8, 8))
    logs = rng.integers(2, size=(8, 8))
    rates = rng.uniform(0.02, 0.98, size=(8, 2))
    weights = rng.dirichlet([1.0, 1.0], size=8)
    # Six nearly certain histories make this log pattern probable enough
    # to finance an order check under the null constraint.
    prior[0, :2] = [0.65, 0.07, 0.28]
    prior[0, 2:] = [0.999, 0.0002, 0.0008]
    logs[0] = 0
    rates[0], weights[0] = [0.999, 0.5], [0.9, 0.1]
    # The order check would help, but the remaining budget cannot cover it.
    prior[1] = [0.5, 0.25, 0.25]
    rates[1] = 0.75
    rates[2] = 0.5
    return prior, mixture.combine(prior, logs, rates, weights)


class FailureLogBudget(unittest.TestCase):
    def test_all_ten_options_and_both_laws(self):
        prior, c = _sample()
        out = m.optimize(prior, c)
        self.assertEqual(out["pay"].dtype, np.bool_)
        for i in range(len(prior)):
            with self.subTest(row=i):
                limit = 0.0008 * 256 * c["evidence"][i]
                allowed = [v for v in _costs(prior, c, i) if v[1] <= limit + 1e-12]
                low = min(v[0] for v in allowed)
                expected, penalty, pay, weight = next(
                    v for v in allowed if v[0] <= low + 1e-12
                )
                self.assertEqual(out["pay"][i], pay)
                self.assertEqual(out["weight"][i], weight)
                self.assertAlmostEqual(out["expected"][i], expected, delta=1e-12)
                self.assertAlmostEqual(out["penalty"][i], penalty, delta=1e-12)
                self.assertAlmostEqual(out["limit"][i], limit, delta=1e-12)
        self.assertTrue(out["pay"][0])
        self.assertTrue(c["pay"][1])
        self.assertFalse(out["pay"][1])
        self.assertEqual(out["weight"][2], 0)

    def test_reply_selects_the_blended_forecast(self):
        prior, c = _sample()
        weights = np.array([0.25, 0.5, 0.75, 1.0, 0.0, 0.5, 0.75, 1.0])
        replies = np.array([2, 0, 1, 2, 0, 1, 0, 1], dtype=np.uint8)
        out = m.after(prior, c, weights, replies)
        for i, (w, reply) in enumerate(zip(weights, replies, strict=True)):
            branch = c[("no", "yes", "mixed")[reply]][i]
            np.testing.assert_allclose(
                out[i], prior[i] + w * (branch - prior[i]), atol=1e-12, rtol=0
            )

    def test_tied_order_cost_prefers_skip_then_smallest_weight(self):
        # Solve .045 + (1-r)/16 + r*(1-r)/(4*(2-r)) = .1025 for r.
        r = (1.92 + sqrt(1.92**2 + 1.92)) / 6
        prior = np.broadcast_to([0.5, 0.25, 0.25], (1, 8, 3))
        c = mixture.combine(prior, np.zeros((1, 8)), np.array([[r]]), np.ones((1, 1)))
        # Isolate tie-breaking from feasibility with an artificially loose budget.
        c["evidence"][:] = 0.5
        costs = _costs(prior, c, 0)
        self.assertAlmostEqual(costs[0][0], costs[-1][0], delta=1e-12)
        self.assertLess(costs[-1][1], 0.0008 * 256 * c["evidence"][0])
        result = m.optimize(prior, c)
        self.assertFalse(result["pay"][0])
        self.assertEqual(result["weight"][0], 0.0)
