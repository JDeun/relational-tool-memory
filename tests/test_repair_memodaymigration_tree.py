"""Brute-force posterior enumeration for synthetic groups of eight policies."""

import unittest
from itertools import product
from math import comb

import numpy as np
from rtm_repair_memodaymigration_tree import plan

eq = np.testing.assert_array_equal


def _enumerate(prior):
    """Score every action triple against every possible three-reply string."""
    states = np.array([[(s >> i) & 1 for i in range(8)] for s in range(256)])
    actions = np.array(list(product(range(8), repeat=3)))
    offered = states[:, actions].transpose(1, 0, 2)
    likelihood = np.array([comb(21, 6 - k) / comb(24, 6) for k in range(4)])
    rewards = np.empty((8, 8, 8, 2, 2, 2))
    for replies in product((0, 1), repeat=3):
        errors = np.count_nonzero(offered != replies, axis=-1)
        joint = likelihood[errors] * prior
        # These are bitwise posterior masses multiplied by the observation
        # probability, so the last two reply branches add without further weights.
        masses = np.maximum(joint @ states, joint @ (1 - states))
        rewards[(..., *replies)] = masses.sum(1).reshape(8, 8, 8)
    return rewards.sum(-1)


def _brute(reward, mode):
    def best(candidates):
        optimum = max(value for value, _ in candidates)
        return next(c for c in candidates if c[0] >= optimum - 1e-12)

    roots = []
    for a in range(8):
        children = []
        for x in range(2):
            second = []
            for b in range(8):
                if mode == "distinct" and b == a:
                    continue
                possible = [
                    c
                    for c in range(8)
                    if mode == "free" or (len({a, b, c}) == 3) == (mode == "distinct")
                ]
                left, right = [
                    best([(reward[a, b, c, x, y], c) for c in possible])
                    for y in range(2)
                ]
                second.append((left[0] + right[0], [b, left[1], right[1]]))
            children.append(best(second))
        (lv, left), (rv, right) = children
        roots.append((lv + rv, [a, left[0], right[0], *left[1:], *right[1:]]))
    return best(roots)


class MigrationTreeTest(unittest.TestCase):
    def test_matches_exhaustive_actions_observations_and_posteriors(self):
        rng = np.random.default_rng(405)
        sparse = np.zeros(256)
        sparse[[2, 11, 13, 97, 139, 177]] = [0.22, 0.25, 0.13, 0.07, 0.15, 0.18]
        priors = [rng.dirichlet(np.full(256, 0.05)), sparse, np.full(256, 1 / 256)]
        for i, prior in enumerate(priors):
            rewards = _enumerate(prior)
            for mode in ("distinct", "free", "repeat"):
                with self.subTest(prior=i, mode=mode):
                    optimum, expected = _brute(rewards, mode)
                    value, tree = plan(prior, mode)
                    self.assertEqual(value.shape, ())
                    self.assertAlmostEqual(float(value), optimum, places=12)
                    eq(tree, expected)

    def test_little_endian_and_without_replacement(self):
        p = np.zeros(256)
        p[[0, 1 << 5]] = 0.5
        value, tree = plan(p, "free")
        # Three observations of the uncertain bit are best. Its majority errs
        # when at least two of the three drawn positions are corrupted.
        error = (comb(6, 2) * 18 + comb(6, 3)) / comb(24, 3)
        self.assertAlmostEqual(float(value), 8 - error, places=13)
        self.assertEqual(tree[0], 5)
        self.assertAlmostEqual(float(plan(p, "distinct")[0]), 7.75, places=13)

    def test_known_states_and_tiebreak(self):
        p = np.eye(256)[[1, 12, 40, 255]]
        for mode in ("distinct", "free", "repeat"):
            value, tree = plan(p, mode)
            np.testing.assert_allclose(value, 8, atol=1e-13, rtol=0)
            expected = [0, 1, 1, 2, 2, 2, 2] if mode == "distinct" else [0] * 7
            eq(tree, np.tile(expected, (4, 1)))

    def test_batched_shapes_and_every_branch(self):
        p = np.random.default_rng(5).dirichlet(np.ones(256), size=(9, 8))
        values = {}
        for mode in ("distinct", "free", "repeat"):
            v, tree = plan(p, mode)
            values[mode] = v
            self.assertEqual(v.shape, (9, 8))
            self.assertEqual(tree.shape, (9, 8, 7))
            self.assertEqual(tree.dtype, np.int64)
            self.assertTrue(((tree >= 0) & (tree < 8)).all())
            single, trace = plan(p[-1, -1], mode)
            eq(tree[-1, -1], trace)
            self.assertAlmostEqual(float(single), v[-1, -1], places=12)
            if mode != "free":
                for x, y in product(range(2), repeat=2):
                    a, b, c = (tree[..., j] for j in (0, 1 + x, 3 + 2 * x + y))
                    eq((a != b) & (b != c) & (a != c), mode == "distinct")
        self.assertTrue((values["free"] + 1e-12 >= values["distinct"]).all())
        self.assertTrue((values["free"] + 1e-12 >= values["repeat"]).all())

    def test_invalid_inputs_and_empty_batch(self):
        for p in (
            np.ones(255),
            np.zeros(256),
            np.full(256, np.nan),
            np.r_[2, -1, np.zeros(254)],
        ):
            with self.assertRaises(ValueError):
                plan(p, "free")
        with self.assertRaises(ValueError):
            plan(np.full(256, 1 / 256), "unknown")
        value, tree = plan(np.empty((0, 256)), "distinct")
        self.assertEqual(value.shape, (0,))
        self.assertEqual(tree.shape, (0, 7))
