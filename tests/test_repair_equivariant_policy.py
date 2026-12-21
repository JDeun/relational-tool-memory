"""Synthetic action, cost and bound tests. No evaluation files are loaded."""

import unittest

import numpy as np
import rtm_repair_equivariant_ceiling as ceiling
import rtm_repair_equivariant_check as check
import rtm_repair_equivariant_damage as damage
import rtm_repair_equivariant_policy as p
import rtm_repair_equivariant_symmetry as symmetry
from test_repair_recheck_reference import reference


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.xy = np.array([[[[0.8, 0.4], [0.8, -0.4], [-0.8, 0.4], [-0.8, -0.4]]]])
        self.topics = np.array([0, 1])

    def test_independent_signs_and_reader_alignment(self):
        xy = np.tile(self.xy.reshape(4, 2), (1024, 1))
        u = {"gate": np.ones(48), "base": np.zeros(48)}
        for sign, label in zip((1, -1, -1, 1), p.VERSIONS, strict=True):
            u[label + "_margin"] = np.full((2, 48, 1, 4096), sign, np.int8)
            u[label + "_external"] = np.full((2, 2, 48, 4096), -sign, np.int8)
            u[label + "_pure"] = np.full((2, 48, 2), sign, np.int8)
        choices, probs = p.heads(u, np.zeros((10, 48)), xy)
        self.assertEqual(len(p.HEADS), len(set(p.HEADS)))
        self.assertEqual(choices.shape, (2, 56, 48, 4096))
        self.assertEqual(probs.shape, (6, 48))
        for i, sign in zip(p.INTERNAL, (1, -1, -1, 1), strict=True):
            self.assertTrue((choices[:, i] == sign).all())
            self.assertTrue(
                (choices[:, p.HEADS.index(p.HEADS[i] + "-linear")] == -sign).all()
            )
        self.assertFalse(choices[:, 1].any())
        for head in ("noFocus", "joint-pureRelation", "routeHalf"):
            np.testing.assert_array_equal(
                choices[1, p.HEADS.index(head), 7], np.sign(xy[:, 0])
            )
        np.testing.assert_array_equal(
            choices[0, p.HEADS.index("base-pureEpisode"), 0], -np.sign(xy[:, 1])
        )

    def test_ceiling_and_blind(self):
        upper, blind, splits = ceiling.bounds(self.xy, self.topics, self.xy)
        self.assertAlmostEqual(upper[0], 0.61375 + 0.21375 * 0.6)
        self.assertAlmostEqual(blind[0], 0.61375 + 0.21375 * 0.4)
        self.assertAlmostEqual(splits[0, 0, 1], splits[0, 0, 0])
        for t in (np.array([1, 1]), np.array([0, 1, 1]), np.array([0.5, 0.5])):
            with self.assertRaises(ValueError):
                ceiling.bounds(self.xy, t, self.xy)

    def test_cost_and_enumeration(self):
        q = np.array([0.75, 0.1])
        checks, _ = check.base.targets(q, self.xy, np.ones(2))
        arr = check.alloc.allocate(checks)
        cost = arr.sum(-1).mean((-1, -2))
        np.testing.assert_allclose(cost, np.tile([[0.6], [0.36]], (4, 1, 1)))
        np.testing.assert_allclose(arr[2, 0, 0, 0, :, 0], [1, 0.2, 0.2, 1])
        on = np.sign(np.stack([self.xy[..., 0], -self.xy[..., 1]])).astype(int)
        res = damage.damage.sweep(
            on[None, None],
            damage.ACTIVE[:, :2],
            damage.UNUSED[:, :2],
            self.topics,
            self.xy,
            arr,
        )
        for e, r in np.ndindex(3, 4):
            Ref = reference(
                on,
                damage.UNUSED[:, :2],
                damage.ACTIVE[:, :2],
                self.topics,
                self.xy,
                arr[r],
                damage.damage.ERROR[e],
            )
            np.testing.assert_allclose(res[e, r, 0, 0], Ref, rtol=0, atol=1e-12)

    def test_state_specific_best_and_arm_gate(self):
        v = np.full((2, 3, 4, 2, 56, 2), 0.61)
        v[:, :, :, :, 0] = 0.68
        v[:, :, :, :, 2] = 0.66
        v[:, :, :, :, 8] = 0.65
        v[1, 2, 2, 0, 47, 1] = 0.675
        v[0, 2, 0, 1, 0, 0] = 0.682
        v[1, 2, 3, 0, 2, 1] = 0.658
        out = damage.compare(v)
        self.assertEqual(out["tests"].sum(), 2)
        self.assertTrue(out["tests"][0, 0, 1, 0, 0])
        self.assertTrue(out["tests"][1, 2, 0, 1, 1])
        self.assertFalse(out["unique"][1, 2, 2, 0, 0, 1])
        self.assertTrue(out["unique"][1, 2, 2, 0, 0, 0])

    def test_symmetry_and_factorial_effects(self):
        m = np.array([[1.0, 2.0, -2.0, -1.0], [3.0, -1.0, -1.0, -2.0]])
        bias, miss = symmetry.flip(m)
        np.testing.assert_array_equal(bias, [[0, 0, 0, 0], [0.5, 1, 1, 0.5]])
        np.testing.assert_array_equal(miss, [[False] * 4, [False, True, True, False]])
        y = np.array([0.71, 0.62, 0.68, 0.69])
        np.testing.assert_allclose(
            symmetry.effects(y[None, None])[0, 0], [0.09, 0.06, 0.07, -0.04]
        )


if __name__ == "__main__":
    unittest.main()
