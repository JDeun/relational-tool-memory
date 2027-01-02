"""R2309–2311. Boundaries, nested stopping sets and paired estimates."""

import itertools
import unittest

import numpy as np
import rtm_carry_online_current_alarm_bound as run


class Bound(unittest.TestCase):
    def test_permissions(self):
        states = np.array(list(itertools.product([0, 1, 2], repeat=3)))
        fire, wait = states != 0, states != 1
        ok = run.attainable(fire, wait)
        cost = np.arange(4.0, 0, -1)[None].repeat(len(states), axis=0)
        low = run.best(cost, fire, wait, ok)
        for i, path in enumerate(states):
            first = next((j for j, v in enumerate(path) if v == 1), 3)
            self.assertEqual(low[i], cost[i, first])
            self.assertFalse(ok[i, first + 1 :].any())

    def test_ties(self):
        a = np.array([[-2.0, 2.0, -2.1]])
        fire, wait = run.space(np.stack([a] * 4), a)["offset"]
        np.testing.assert_array_equal(fire, [[True, True, False]])
        np.testing.assert_array_equal(wait, [[True, False, True]])
        np.testing.assert_array_equal(
            run.attainable(fire, wait), [[True, True, False, False]]
        )

    def test_aggregate(self):
        rng = np.random.default_rng(230901)
        d = rng.normal(size=(3, 128, 64))
        mask = rng.random(d.shape) < 0.07
        draws = run.trial.review.paired.draws()[:100]
        v = run.summarize({0: (d * mask).sum(-1).ravel()}, mask, draws)[0]
        expected = run.trial.compare(d, mask, draws)
        for k in v:
            np.testing.assert_allclose(v[k], expected[k], atol=1e-14, rtol=0)
