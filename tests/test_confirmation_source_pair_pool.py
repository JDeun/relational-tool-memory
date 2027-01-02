import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_pair_pool as model


class TestPool(unittest.TestCase):
    def test_vote(self):
        pair = np.broadcast_to(np.array([0.0, 1.0]), (3, 10, 32, 2))
        y = np.arange(32) % 2
        vote, oracle = model.cost.controls(y)
        counts = (4 * vote).astype(int)
        previous = np.full((3, 12, 5, 32), 0.5)
        previous[:, -2:] = np.stack((vote, oracle))
        doc, arrays = model.evaluate(pair, counts, y, model.cost.score(previous, y))
        np.testing.assert_array_equal(
            arrays["probability"][:, 0], np.broadcast_to(vote, (3, 5, 32))
        )
        self.assertEqual(doc["flags"], [[True, True, True, False]] * 3)
        np.testing.assert_allclose(doc["tie"], 0.25)

    def test_conserve(self):
        pair = np.random.default_rng(12).uniform(size=(3, 10, 32, 2))
        ones = np.repeat(np.arange(6)[:, None], 32, axis=1)
        np.testing.assert_allclose(
            model.pool(pair, ones, 5), model.pool(pair[..., ::-1], 5 - ones, 5)
        )
        with self.assertRaises(ValueError):
            model.pool(pair, ones + 1, 5)
