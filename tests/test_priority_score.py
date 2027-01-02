"""Check the causal test against explicitly enumerated observed groups and hidden causes."""

import unittest
from itertools import product

import numpy as np
import rtm_priority_score as test
import rtm_retrieval_nonlinear as ext


def trial(p):
    obs = np.broadcast_to(
        np.array([[0, 1], [1, 0]], dtype=np.uint8)[:, :, None], (2, 2, 2, 12)
    ).copy()
    e = {"observed": obs, **test.obs.model(obs)}
    v = test.plan.prepare(p, e["grid"], e["q"])
    replies = np.stack([np.broadcast_to(np.arange(2)[:, None], obs.shape), obs])
    replies = np.where(v["request"][:, None, None, None], replies, 2)
    y = np.tile([1, 1, 0, 0], 12)
    a = {"truth": np.array([[y, 1 - y], [1 - y, y]], dtype=np.uint8), "probe": replies}
    return v, e, a


class Priority(unittest.TestCase):
    def test_revision_recovers_two_possible_causes_then_identifies_one(self):
        world = np.outer([0.75, 0.25], [0.75, 0.25])
        p = np.array([0.2, 0.8])
        for bit, kind in product(range(2), repeat=2):
            old, weights = test.rebuild(p, world, bit, kind, None)
            self.assertEqual(np.count_nonzero(weights), 2)
            for reply in range(2):
                if kind and bit != reply:
                    with self.assertRaises(ValueError):
                        test.rebuild(p, world, bit, kind, reply)
                    continue
                result, post = test.rebuild(p, world, bit, kind, reply)
                self.assertEqual(np.count_nonzero(post), 1 + kind)
                np.testing.assert_array_equal(
                    result, old if kind else (1 - p if reply else p)
                )
                np.testing.assert_array_equal(
                    test.rebuild(p, world, bit, kind, None)[0], old
                )
        with self.assertRaises(ValueError):
            test.rebuild(p, world, 1, 0, 2)

    def test_uninformative_readers(self):
        v, e, a = trial(np.full((2, 5, 12, 4), 0.5))
        self.assertFalse(v["mask"][:, :, :3].any())
        self.assertTrue(v["mask"][:, :, 3].any())
        raw = test.evaluate(v, e, a)
        np.testing.assert_allclose(raw["mean"][:, :, :3], 0.25)
        np.testing.assert_allclose(
            raw["mean"], 0.25 + 0.04 / 48 * raw["count"], atol=1e-12
        )
        self.assertFalse(raw["decisions"].any())

    def test_four_hidden_histories_same_observation_but_distinct_isolated_code(self):
        y = np.tile([1.0, 1.0, 0.0, 0.0], (2, 5, 12, 1))
        v, e, a = trial(y)
        raw = test.evaluate(v, e, a)
        np.testing.assert_allclose(raw["count"][:, :, 0], 3)
        np.testing.assert_allclose(raw["mean"][:, :, 1], 0.625 * 0.09 + 0.375 * 0.25)
        np.testing.assert_allclose(raw["mean"][:, :, 4], 0.25)
        np.testing.assert_allclose(raw["mean"][:, :, 5], 0.25)
        np.testing.assert_allclose(raw["mean"][:, :, 6], 0.1875)
        for o in (0, 1):
            possible = e["conditional"][o].nonzero()
            self.assertEqual(len(possible[0]), 2)
            self.assertEqual(len(set(possible[1])), 2)
        # A wrong explanation or a skipped observation must not be silently consumed.
        a["probe"][0] = 2
        with self.assertRaises(AssertionError):
            test.evaluate(v, e, a)

    def test_full_joint_alert_grid_against_naive_replay(self):
        p = np.random.default_rng(5897).uniform(size=(2, 5, 12, 4))
        v, e, a = trial(p)
        r = test.evaluate(v, e, a)
        i, j = 0, 1
        # For each tool, sum explicitly over the 4096 observed alert patterns,
        # using the two possible local causes and the resulting action.
        grid = e["grid"]
        targets = a["truth"][0].reshape(2, 12, 4)
        sums = {}
        for t, c, policy in product((0, 7, 11), range(2), (0, 1, 2, 3)):
            pred = v["initial"][i, j, policy, grid[:, t], t]
            buy = v["mask"][i, j, policy, :, t]
            if policy in (0, 3):
                pred[buy] = p[i, j, t] if not c else 1 - p[i, j, t]
            loss = ((pred - targets[c, t]) ** 2).mean(-1) + buy * 0.01
            w = e["weight"] * e["conditional"][grid[:, t], :, c].sum(-1)
            # Avoid coupling loop order when accumulating the two branches.
            key = (t, policy)
            sums[key] = sums.get(key, 0) + w @ loss
        for (t, policy), cost in sums.items():
            self.assertAlmostEqual(cost, r["tool"][i, j, policy, t], places=12)
        self.assertLessEqual(v["mask"].sum(-1).max(), 3)
        self.assertTrue((v["mask"][:, :, 3] <= grid).all())
        self.assertFalse(r["mass"][:, :, [1, 4, 5, 6]].any())

    def test_nonlinearity_precedes_display_combination(self):
        order = ext.base.data.prior.old.orders()[1]
        s = np.tile([4.0, 2.0], 112)[order]
        direct = np.linspace(-1, 1, 112)
        p = np.full((1, 2, 48), 0.5)
        history = {
            "prob": p,
            "score": np.stack([direct, direct]),
            "mask": np.zeros((2, 2, 2, 48), bool),
        }
        v = ext.prepare({"signal": s}, history)
        np.testing.assert_allclose(v["tanh"], (np.tanh(4) - np.tanh(2)) / 2)
        self.assertGreater(abs(v["tanh"][0] - np.tanh(1)), 0.5)
        self.assertEqual(v["prob"].shape, (2, 2, 48))
