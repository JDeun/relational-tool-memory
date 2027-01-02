"""Independent flat-state reference tests for the 625-state trust filters."""

import itertools
import unittest

import numpy as np
import rtm_repair_partial_filter as filt

ROUTES = np.asarray(list(itertools.product(range(5), repeat=4)))


def product(p):
    a = np.ones(625)
    for column in ROUTES.T:
        a *= np.bincount(column, p, minlength=5)[column]
    return a


def initial():
    x = np.where((ROUTES == 4).any(1), 0, 0.115 / 255)
    x[(ROUTES == np.arange(4)).all(1)] = 0.85
    x[-1] = 0.035
    return (x + product(x)) / 2


def reference(seen, flip, reply, method):
    """Enumerate all possible routes for one synthetic trajectory."""
    base = initial()
    p = base if method < 2 else product(base)
    codes = []
    for t, (x, changed, bit) in enumerate(zip(seen, flip, reply, strict=True)):
        one = np.r_[x, 0.5][ROUTES]
        modes = []
        for service in (0, 1):
            mass = []
            for code in range(4):
                pattern = [code // 2, code % 2]
                cells = one[:, 2 * service : 2 * service + 2]
                prob = np.where(pattern, cells, 1 - cells).prod(1)
                mass.append(float(p @ prob))
            modes.append(next(i for i, v in enumerate(mass) if max(mass) - v <= 1e-12))
        codes.append(modes)
        flags = x.copy()
        if changed >= 0:
            flags[changed] ^= 1
        log = np.r_[np.where(flags == bit, 0.99, 0.01), 0.5]
        q = p * log[ROUTES[:, t % 4]]
        q /= q.sum()
        p = (31 * q + base) / 32
        if method == 0:
            p = (59 * q + base) / 64
            for j, column in enumerate(ROUTES.T):
                key = np.delete(ROUTES, j, axis=1) @ [25, 5, 1]
                other = np.bincount(key, q)
                new = np.bincount(column, base)
                p += other[key] * new[column] / 64
        elif method == 2:
            p = product(p)
    return np.asarray(codes), p


class PartialFilterTest(unittest.TestCase):
    def test_prior_and_single_step_hazard(self):
        pi = filt.prior()
        self.assertEqual(pi.shape, (625,))
        self.assertEqual(pi.dtype, np.float64)
        self.assertTrue((pi > 0).all())
        self.assertAlmostEqual(pi.sum(), 1)
        np.testing.assert_allclose(pi, initial(), rtol=1e-13, atol=0)
        seen = np.array([[[[0, 1, 1, 1]]]])
        _, final = filt.replay(seen, np.array([[[[-1]]]]), np.array([[[[1]]]]))
        local, whole, projected = final[:, 0, 0, 0]
        self.assertGreater(abs(local - whole).max(), 1e-5)
        q = pi * np.array([0.01, 0.99, 0.99, 0.99, 0.5])[ROUTES[:, 0]]
        q /= q.sum()
        for col in ROUTES.T:
            expected = np.bincount(col, (31 * q + pi) / 32)
            for x in (local, whole):
                np.testing.assert_allclose(np.bincount(col, x), expected, atol=1e-14)
        np.testing.assert_allclose(projected, product(projected), atol=1e-14)

    def test_independent_enumeration_across_scenarios(self):
        rng = np.random.default_rng(103)
        seen = rng.integers(2, size=(2, 2, 9, 4), dtype=np.int8)
        flip = rng.integers(-1, 4, size=(3, 2, 2, 9), dtype=np.int8)
        reply = rng.integers(2, size=flip.shape, dtype=np.int8)
        originals = tuple(x.copy() for x in (seen, flip, reply))
        codes, final = filt.replay(seen, flip, reply)
        self.assertEqual(codes.shape, (3, 3, 2, 2, 9, 2))
        self.assertEqual(final.shape, (3, 3, 2, 2, 625))
        self.assertEqual(codes.dtype, np.int8)
        self.assertEqual(final.dtype, np.float64)
        np.testing.assert_allclose(final.sum(-1), 1, rtol=0, atol=1e-13)
        self.assertTrue((final > 0).all())
        for m, s, f, k in np.ndindex(3, 3, 2, 2):
            expected, p = reference(seen[f, k], flip[s, f, k], reply[s, f, k], m)
            np.testing.assert_array_equal(codes[m, s, f, k], expected)
            np.testing.assert_allclose(final[m, s, f, k], p, atol=1e-14, rtol=1e-12)
        for x, orig in zip((seen, flip, reply), originals, strict=True):
            np.testing.assert_array_equal(x, orig)

    def test_joint_modes_unrelated_bits_and_ties(self):
        # Service one can only emit 01 or 10. Marginal thresholding would
        # invent 00. Service two has two separate fair bits, so 00 wins.
        p = np.zeros(filt.SHAPE)
        p[0, 1, 4, 4] = 0.5 - 2e-13
        p[1, 0, 4, 4] = 0.5 + 2e-13
        x = np.array([0, 1, 0, 1])
        np.testing.assert_array_equal(filt._predict(p, x), [1, 0])
        p[0, 1, 4, 4], p[1, 0, 4, 4] = 0.49, 0.51
        np.testing.assert_array_equal(filt._predict(p, x), [2, 0])

    def test_receipt_delay_and_replay_restoration(self):
        seen = np.tile([0, 1, 1, 0], (1, 1, 10, 1))
        flip = np.full((2, 1, 1, 10), -1)
        reply = np.zeros_like(flip)
        before, state = filt.replay(seen, flip, reply)
        reply[0, 0, 0, 4] ^= 1
        changed, other = filt.replay(seen, flip, reply)
        np.testing.assert_array_equal(changed[..., :5, :], before[..., :5, :])
        np.testing.assert_array_equal(other[:, 1], state[:, 1])
        self.assertTrue(np.any(other[:, 0] != state[:, 0]))
        reply[0, 0, 0, 4] ^= 1
        restored, last = filt.replay(seen, flip, reply)
        np.testing.assert_array_equal(restored, before)
        np.testing.assert_array_equal(last, state)

    def test_bad_histories(self):
        x = np.zeros((2, 1, 4, 4), dtype=np.int8)
        z = np.zeros((1, 2, 1, 4), dtype=np.int8)
        for args in (
            (x[:, :, :, :3], z, z),
            (x, z[..., :-1], z[..., :-1]),
            (x, z, z[:, 0]),
            (x + 2, z, z),
            (x, z - 2, z),
            (x, z + 4, z),
            (x, z, z + 2),
            (x, z.astype(float), z),
        ):
            with self.assertRaises(ValueError):
                filt.replay(*args)


if __name__ == "__main__":
    unittest.main()
