"""Test counterfactual balancing, ties and work conservation."""

import unittest

import numpy as np
import rtm_pair_half_budget as budget


class Half(unittest.TestCase):
    def test_schedule(self):
        for assignment in budget.schedules().values():
            self.assertEqual(assignment.shape, (4, 4, 8))
            for i in range(4):
                np.testing.assert_array_equal((assignment == i).sum(1), np.ones((4, 8)))
                np.testing.assert_array_equal((assignment == i).sum(2), np.full((4, 4), 2))

    def test_boundary(self):
        assignment = budget.schedules()[827]
        values = np.broadcast_to(np.array([0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0])[None, :, None], (4, 8, 4)).reshape(
            32, 4
        )
        a = budget.allocate(values, assignment).reshape(4, 8, 4)
        np.testing.assert_allclose(a[:, :2], 0)
        np.testing.assert_allclose(a[:, 2:5], 1 / 3)
        np.testing.assert_allclose(a[:, 5:], 1)
        np.testing.assert_allclose(budget.allocate(values * 0, assignment), 0.5)

    def test_no_cross_block(self):
        x = np.arange(128).reshape(32, 4)
        a = budget.schedules()[829]
        old = budget.allocate(x, a)
        x[:8] *= -1
        new = budget.allocate(x, a)
        np.testing.assert_array_equal(new[8:], old[8:])
        np.testing.assert_array_equal(new[:8], 1 - old[:8])


class Commitment(unittest.TestCase):
    def test_choice_shape_and_direction(self):
        rng = np.random.default_rng(831)
        n = 32
        rows = [[0, v, 0.5] for v in rng.dirichlet(np.ones(16), size=256).tolist()]
        # Convert to paired mixtures with identical conditional forecasts.
        for row in rows:
            row[1] = [v / 2 for v in (np.array(row[1][:8]) / sum(row[1][:8])).tolist()] * 2
        shape = (2, n, 4, 16)
        train = {"linear": rng.normal(size=(n, 4, 16)), "quadratic": rng.normal(size=(n, 4, 152))}
        models = {}
        for name in budget.fit.lm.infer.MODELS:
            models[name] = {"input": budget.study.digest(rows), "anchors": np.zeros((4, 32)).tolist()}
            for k in ("aligned", "random"):
                models[name][k] = rng.normal(size=shape).reshape(-1, 16).tolist()
                train[f"{name}/{k}"] = rng.normal(size=(n, 4, 152))
        decisions, selected, base = budget.policy(
            (train, rng.normal(size=(n, 4, 1))), rows, models, budget.schedules()[827]
        )
        self.assertEqual(base.shape, (n, 4))
        self.assertEqual(selected.shape, (n, 4, 2))
        np.testing.assert_allclose(selected.sum(-1), 1)
        np.testing.assert_allclose(decisions["uniform"], 0.5)
        self.assertEqual(set(decisions), set(train) | {"value", "uncertainty", "uniform"})
