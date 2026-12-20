"""Audit the ordering of actual verification replies under heterogeneous request batches."""

import unittest

import numpy as np
import rtm_prefix_scope_score as score


def fixture(p):
    env = score.scope.grid()
    p = np.broadcast_to(p, (2, 3, 48))
    v = score.frozen.prepare(np.stack([p, 1 - p], 2), env)
    mask = v["request"]
    y = np.tile([1, 1, 0, 0], 12)
    truth = np.array([[y, 1 - y], [1 - y, y]], np.uint8)
    obs = np.where(mask[:, :, None, :], np.arange(2)[:, None], 2).astype(np.uint8)
    return v, env, {"truth": truth, "reply": obs}


class TestScopeScore(unittest.TestCase):
    def test_concentrated_and_independent_changes(self):
        # Perfect meaning: checking all siblings via one request is exact only
        # in the fully shared condition. Each tool pays once, not per sibling.
        v, env, events = fixture(np.tile([1, 1, 0, 0], 12))
        metrics = score.enumerate_cost(v, env, events)
        costs = metrics["cost"]
        np.testing.assert_allclose(costs[..., 0], 0.1875)
        np.testing.assert_allclose(costs[..., 1], 0.1875 * 0.75 + 0.01)
        np.testing.assert_allclose(costs[:, :, 0, 3], 0.375 * 0.75 + 0.01)
        np.testing.assert_allclose(costs[:, :, 4, 3], 0.01)
        np.testing.assert_allclose(metrics["purchases"][..., 0], 0)
        np.testing.assert_allclose(metrics["purchases"][..., 1:], 12)
        self.assertFalse(score.paired(metrics["tool"])["decisions"][1])

    def test_branch_indices_and_unobserved_cases(self):
        rng = np.random.default_rng(5880)
        p = rng.uniform(0.3, 0.7, (2, 3, 12, 4))
        for i in range(12):
            if i % 3:
                p[:, :, i, i % 4] = 0.98
        v, env, events = fixture(p.reshape(2, 3, 48))
        result = score.enumerate_cost(v, env, events)
        self.assertTrue((v["buy"].sum(-1) == 8).any())
        for t in range(12):
            for w, bits in enumerate(env["bits"]):
                k = (1, 2, 2, 5, 1, t)
                q = v["index"][1, 2, t]
                expected = v["forecast"][k][bits[q]]
                y = np.array([1, 1, 0, 0]) ^ bits
                cost = np.mean((expected - y) ** 2) + 0.01 * v["buy"][k]
                self.assertAlmostEqual(result["branch"][k][w], cost)
        events["reply"][events["reply"] == 2] = 1
        with self.assertRaises(AssertionError):
            score.enumerate_cost(v, env, events)

    def test_budget_and_paired_uncertainty(self):
        v, env, events = fixture(0.5)
        result = score.enumerate_cost(v, env, events)
        np.testing.assert_allclose(result["cost"], 0.25)
        np.testing.assert_array_equal(result["purchases"], 0)
        tool = np.full((2, 3, 5, 7, 12), 0.20)
        tool[:, 1, :, 5] = 0.18
        tool[:, 0, :, 5] = 0.17
        np.testing.assert_array_equal(score.paired(tool)["decisions"], [True, True])
        tool[1, 1, :, 1, 1:] = 0.18
        tool[1, 2, :, 5] = 0.17
        np.testing.assert_array_equal(score.paired(tool)["decisions"], [False, False])
