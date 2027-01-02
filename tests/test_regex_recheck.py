import unittest

import numpy as np
import rtm_regex_recheck as r


class Recheck(unittest.TestCase):
    def test_conditional_matches_independent_update(self):
        rng = np.random.default_rng(19)
        theta = rng.uniform(0.01, 0.99, (6, 33))
        mix = rng.dirichlet(np.ones(6))
        x = rng.integers(0, 2, (17, 31))
        v = r.component(x, theta, mix)
        for j in range(2):
            obs = np.column_stack([x, np.full(len(x), j)])
            prob = mix * np.prod(
                np.where(obs[:, None, :], theta[:, :32], 1 - theta[:, :32]), axis=-1
            )
            np.testing.assert_allclose(
                v[:, j + 1], prob @ theta[:, 32] / prob.sum(1), atol=1e-12, rtol=0
            )

    def test_choice_without_new_evidence_cannot_use_outcome(self):
        with np.load(r.DEST.with_suffix(".npz")) as v:
            check = v["verify"]
            self.assertEqual(check.shape, (3, 4, 2, 3, 3, 2048))
            self.assertFalse(check[..., 0, :].any())
            self.assertTrue(check[..., 1, :].all())
            self.assertTrue((np.diff(check.astype(int), axis=3) >= 0).all())
            f = v["following"]
            np.testing.assert_array_equal(f[~check][:, 0], f[~check][:, 1])
            self.assertTrue((v["expected"][:, 0] != v["expected"][:, 1]).all())
            z = v["estimates"]
            cost = v["policyCosts"]
            for j in range(2):
                p = z[..., j + 1, None]
                best = ((1 - p) * cost[1] + p * cost[0]).argmin(-1)
                np.testing.assert_array_equal(best, f[:, :, 0, 0, 1, :, j])

    def test_equal_future_means_no_value(self):
        x = np.full((3, 4, 10, 3), 0.75)
        cost = np.array([[0.01, 0.03, 0.05], [0.2, 0.1, 0.08]])
        plan = r.plan(x, cost)
        self.assertFalse(plan["verify"][..., 2, :].any())
        np.testing.assert_allclose(plan["gain"], 0, atol=1e-12)
