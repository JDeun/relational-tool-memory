import unittest
from itertools import product

import numpy as np
import rtm_carry_online_budget_confirmation_source_three_flip as m


class ThreeFlip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = np.array(list(product(range(33), range(9), range(9))), dtype=np.int8)
        cls.paths = ((1, 39, 42), (15, 36, 43), (31, 33, 47))
        cls.q = np.array([0.23, 0.72])

    def test_mirrored_labels_and_identical_observation_laws(self):
        self.assertEqual(m.signature(self.paths[0]), (1, 1, 2))
        self.assertEqual(m.mirror(self.paths[0]), (31, 33, 46))
        reflected = tuple(m.mirror(path) for path in self.paths)
        for original, other in zip(self.paths, reflected, strict=True):
            self.assertEqual(m.mirror(other), original)
            np.testing.assert_array_equal(
                np.add(m.signature(original), m.signature(other)), [32, 8, 8]
            )
        a = m.law(self.grid, self.paths, self.q)
        b = m.law(self.grid, reflected, self.q)
        np.testing.assert_array_equal(a, b[..., ::-1])
        np.testing.assert_allclose(a.sum((1, 2)), b.sum((1, 2)), atol=1e-15, rtol=0)
        self.assertGreater(np.abs(a - b).sum(), 0.1)

    def test_full_joint_against_forward_trial_convolution(self):
        grid = np.random.default_rng(513).permutation(self.grid)
        actual = m.law(grid, self.paths, self.q)
        for j, path in enumerate(self.paths):
            for current in (0, 1):
                state = 1 - current
                pmfs = [np.ones(1) for _ in range(3)]
                for pos in range(1, 49):
                    seg = int(pos > 32) + int(pos > 40)
                    p = self.q[state]
                    pmfs[seg] = np.convolve(pmfs[seg], [1 - p, p])
                    if pos in path:
                        state ^= 1
                full = np.einsum("i,j,k->ijk", *pmfs)
                np.testing.assert_allclose(
                    actual[:, j, current], full[tuple(grid.T)] / 6, rtol=1e-13, atol=0
                )

    def test_pair_rng_and_both_response_models(self):
        joint = np.zeros((2673, 3, 2))
        joint[[1, 9], 0, 0] = [0.125, 0.375]
        joint[[13, 15], 1, 1] = [0.375, 0.125]
        for env, noise in product((0, 1), repeat=2):
            got = m.sample(joint, self.q, env, noise, 23)
            self.assertEqual(got.shape, (128, 2))
            self.assertEqual(got.dtype, np.int64)
            rng = np.random.default_rng(np.random.SeedSequence([5658, env, noise, 23]))
            y = rng.integers(0, 2, 128)
            expected = np.empty(128, dtype=int)
            expected[y == 0] = np.where(rng.random((y == 0).sum()) < 0.25, 1, 9)
            expected[y == 1] = np.where(rng.random((y == 1).sum()) < 0.75, 13, 15)
            rate = self.q[y]
            if noise:
                rate = rng.beta(99 * rate, 99 * (1 - rate))
            np.testing.assert_array_equal(got[:, 0], expected)
            np.testing.assert_array_equal(got[:, 1], rng.binomial(256, rate))

    def test_invalid_inputs(self):
        for path in (
            (1, 2),
            (0, 36, 43),
            (32, 35, 43),
            (7, 40, 43),
            (7, 35, 48),
            (7, 35.5, 43),
            (True, 35, 43),
        ):
            with self.assertRaises(ValueError):
                m.mirror(path)
        with self.assertRaises(ValueError):
            m.law(self.grid, (self.paths[0],) * 3, self.q)
        with self.assertRaises(ValueError):
            m.law(np.zeros_like(self.grid), self.paths, self.q)
        joint = np.full((2673, 3, 2), 1 / (2673 * 6))
        args = [joint, self.q, 0, 0, 0]
        for i, value in (
            (0, joint * 2),
            (1, [0, 0.4]),
            (1, [0.2, np.nan]),
            (2, 2),
            (3, 2),
            (3, True),
            (4, 64),
            (4, -1),
        ):
            trial = args.copy()
            trial[i] = value
            with self.subTest(i=i), self.assertRaises(ValueError):
                m.sample(*trial)


if __name__ == "__main__":
    unittest.main()
