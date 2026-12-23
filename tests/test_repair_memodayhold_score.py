"""Synthetic matched-world and allocation checks for the R8396 replication."""

import unittest

import numpy as np
from rtm_repair_memodayhold_policy import freeze
from rtm_repair_memodayhold_score import _compare, evaluate
from rtm_repair_memomatrix_data import simulate


class DayHoldScore(unittest.TestCase):
    def test_follow_conditional_questions(self):
        n = 24
        raw = simulate(58123, n, True)
        logits = np.random.default_rng(701).normal(size=(2, n, 21, 4, 3, 4))
        policy = freeze(raw["a"], raw["h"], logits)
        z = evaluate(raw, policy)
        self.assertEqual(z["decisions"].shape, (2, 3, n, 4, 4, 5))
        for i in range(n):
            for fork, days in enumerate(raw["y"][i]):
                a = policy["first"][i]
                r = days[a]
                b = policy["second"][i, r]
                s = days[b]
                np.testing.assert_array_equal(z["receipt"][i, fork], [r, s])
                one = policy["choices"][:, i, 1 + r]
                both = policy["choices"][:, i, 5 + 4 * r + s]
                guard = (r == raw["h"][i, a]) and (s == raw["h"][i, b])
                guarded = np.where(guard & (one == raw["h"][i, 4:, None]), one, both)
                expected = np.stack((guarded, both, one), axis=1)
                np.testing.assert_array_equal(z["decisions"][:, :, i, fork], expected)
                correct = expected == days[4:, None]
                np.testing.assert_array_equal(
                    z["byGroup"][:, :, i, fork], correct.mean(axis=2)
                )
        np.testing.assert_allclose(
            z["delta"][..., 1:3],
            z["byException"][:, :2, :2, 1, 0] - z["byException"][:, 2:, :2, 1, 0],
            atol=1e-12,
        )
        np.testing.assert_array_equal(z["interval"][:, 1, 3], 0)
        np.testing.assert_array_equal(z["byFork"][:, :, 1, 4], 1)
        policy["guarded"][0, 0, 0, 0, 0] = 4
        with self.assertRaises(ValueError):
            evaluate(raw, policy)

    def test_explicit_resampling_and_reselection(self):
        n = 13
        rng = np.random.default_rng(555)
        exception = np.arange(4)[None, :] <= np.arange(n)[:, None] % 4
        hits = rng.random((2, 3, n, 4, 4, 5)) < 0.5
        delta, interval = _compare(hits, exception)
        samples = np.random.default_rng(839604).integers(n, size=(4096, n))
        rows = np.vstack((np.arange(n), samples))
        for j in range(2):
            # Compute means after explicitly duplicating each sampled history.
            rates = hits[j].mean(axis=(2, 3))[:, rows].mean(axis=2)
            best = rates[:2, :, 1:].max(axis=(0, 2))
            for stage in (0, 1):
                overall = rates[stage, :, 0]
                effects = []
                for fork in (0, 1):
                    gain = (
                        hits[j, stage, :, fork, :, 0].astype(int)
                        - hits[j, 2, :, fork, :, 0]
                    )
                    sampled = (gain * exception)[rows].sum(axis=(1, 2))
                    effects.append(sampled / exception[rows].sum(axis=(1, 2)))
                change = np.column_stack(
                    (
                        overall - rates[2, :, 0],
                        *effects,
                        overall - rates[1, :, 0],
                        overall - best,
                    )
                )
                np.testing.assert_allclose(delta[j, stage], change[0], atol=1e-12)
                np.testing.assert_allclose(
                    interval[j, stage],
                    np.percentile(change[1:], [2.5, 97.5], axis=0).T,
                    atol=1e-12,
                )
