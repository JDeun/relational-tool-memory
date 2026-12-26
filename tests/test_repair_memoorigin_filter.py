"""Synthetic orientation assignment and posterior checks for R8131."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_memoorigin_filter import infer


def fixture():
    rng = np.random.default_rng(78912)
    return (
        rng.integers(2, size=(1024, 8, 4)),
        rng.integers(2, size=(1024, 8, 4)),
        rng.integers(2, size=(1024, 8, 2)),
        rng.integers(2, size=(1024, 8, 2)),
    )


def enumerate_assignments(flag, errors):
    orientations = np.array(list(product((0, 1), repeat=8)))
    # Uniform independent assignments and common orientations each have
    # half the prior. All-zero and all-one occur under either hypothesis.
    rates = (1 + 6 * (orientations[:, :, None] ^ flag)) / 16
    weights = np.where(errors, rates, 1 - rates).prod((1, 2))
    pooled = weights[[0, -1]] / 4
    weights /= 512
    common = pooled.sum() / (weights.sum() + pooled.sum())
    individual = weights @ orientations / weights.sum()
    shared = np.full(8, pooled[1] / pooled.sum())
    mix = (weights @ orientations + pooled[1]) / (weights.sum() + pooled.sum())
    hard = shared if common > 0.5 + 1e-12 else individual
    return common, np.column_stack(
        (mix, individual, shared, hard, np.full(8, 0.5), np.zeros(8))
    )


class TestOriginFilter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = fixture()
        cls.calls = []

        def reveal(indices):
            cls.calls.append(indices.copy())
            # Each reporter's truth is the bit pair (1,0).
            return 1 - indices

        cls.x = infer(*cls.inputs, reveal)

    def test_exhaustive_orientation_prior(self):
        flag, errors, _, _ = self.inputs
        for row in range(12):
            common, belief = enumerate_assignments(flag[row], errors[row])
            self.assertAlmostEqual(self.x["common"][row], common, places=13)
            np.testing.assert_allclose(
                self.x["belief"][row], belief, rtol=0, atol=1e-14
            )

    def test_joint_report_marginalization_and_ties(self):
        flag = np.tile([0, 0, 1, 1], (1024, 8, 1))
        errors = np.tile([0, 1, 0, 1], (1024, 8, 1))
        current = np.zeros((1024, 8, 2), int)
        x = infer(flag, errors, current, current, lambda choice: 1 - choice)
        np.testing.assert_array_equal(x["common"], 0.5)
        np.testing.assert_array_equal(x["belief"][..., :5], 0.5)
        np.testing.assert_array_equal(x["belief"][..., 5], 0)
        # The flat policy averages joint likelihoods across two possible
        # orientations. It does not assume two independent 1/4 error rates.
        flat = np.array([9 * 153, 3 * 39, 3 * 39, 25])
        trusted = np.array([9 * 225, 3 * 15, 3 * 15, 1])
        np.testing.assert_allclose(x["posterior"][0, 0, 4], flat / flat.sum())
        np.testing.assert_allclose(x["posterior"][0, 0, 5], trusted / trusted.sum())
        np.testing.assert_array_equal(x["choice"], 0)
        np.testing.assert_array_equal(x["pre"], 0)
        np.testing.assert_array_equal(x["paths"], 2)

    def test_budget_choice_and_reveal_timing(self):
        x = self.x
        self.assertEqual(len(self.calls), 1)
        np.testing.assert_array_equal(self.calls[0], x["choice"])
        np.testing.assert_array_equal(x["review"], 1 - x["choice"])
        np.testing.assert_allclose(x["posterior"].sum(-1), 1, rtol=0, atol=1e-14)
        self.assertEqual(set(np.unique(x["choice"])), {0, 1})
        for group, source, arm in np.ndindex(5, 8, 6):
            p = x["posterior"][group, source, arm]
            expected = []
            for service in range(2):
                bits = (np.arange(4) >> (1 - service)) & 1
                total = 0.0
                for reply in range(2):
                    probability = p[bits == reply].sum()
                    conditional = np.where(bits == reply, p / probability, 0.0)
                    total += conditional.max() * probability
                expected.append(total)
            chosen = int(expected[1] > expected[0] + 1e-12)
            self.assertEqual(x["choice"][group, source, arm], chosen)
            q = np.where(((np.arange(4) >> (1 - chosen)) & 1) == 1 - chosen, p, 0.0)
            q /= q.sum()
            self.assertEqual(
                x["paths"][group, source, arm], np.flatnonzero(q >= q.max() - 1e-12)[0]
            )
        changed = infer(*self.inputs, lambda choice: choice)
        for key in ("common", "belief", "posterior", "pre", "choice"):
            np.testing.assert_array_equal(changed[key], x[key])
        self.assertTrue((changed["paths"] != x["paths"]).all())

    def test_current_observations_stay_local(self):
        flag, errors, current, obs = self.inputs
        altered = obs.copy()
        altered[:, 0] ^= 1
        changed = infer(flag, errors, current, altered, lambda choice: 1 - choice)
        np.testing.assert_array_equal(changed["common"], self.x["common"])
        np.testing.assert_array_equal(changed["belief"], self.x["belief"])
        np.testing.assert_array_equal(
            changed["posterior"][:, 1:], self.x["posterior"][:, 1:]
        )

    def test_invalid_public_and_revealed_records(self):
        for i in range(4):
            inputs = fixture()
            inputs[i].flat[0] = -1
            with self.subTest(index=i), self.assertRaises(ValueError):
                infer(*inputs, None)
        with self.assertRaises(ValueError):
            infer(*self.inputs, lambda choice: np.full_like(choice, 2))
