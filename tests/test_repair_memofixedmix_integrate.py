"""Analytic fixtures for the fixed-weight recheck integrator."""

import unittest

import numpy as np
from rtm_repair_memofixedmix_integrate import integrate


def _zeros(k):
    dims = (2, 3, 64, 2, 2, 2)
    return np.zeros((*dims, k), np.int8), np.zeros((*dims, 2, 3, k), np.int8)


def _difference(old, new):
    # Distribution of the difference between two independent audit counts.
    step = ((1 - old) * new, (1 - old) * (1 - new) + old * new, old * (1 - new))
    pmf = [1]
    for _ in range(12):
        pmf = np.convolve(pmf, step)
    return pmf


class FixedMix(unittest.TestCase):
    def test_constant_and_tied_votes(self):
        base, flip = _zeros(4)
        base[:] = flip[:] = [0, 1, -1, 0]
        y = integrate(base, flip)
        self.assertEqual(y["groups"].shape, (2, 16, 4, 4))
        np.testing.assert_allclose(y["groups"], 0.5, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            y["changed"], np.tile([0, 1, 1, 0], (2, 16, 4, 1)), atol=1e-12, rtol=0
        )

    def test_recheck_one_informative_record(self):
        base, flip = _zeros(3)
        # Methods retain, replace, or mix opposite votes. Model 0 sees
        # only the old source and model 1 sees only the recent one.
        for slot, version in enumerate(np.indices((2, 2))):
            original = 1 - 2 * version
            base[slot] = original[..., None]
            flip[slot] = original[..., None, None, None]
            flip[slot, ..., slot, :, 1] = -original[..., None]
            flip[slot, ..., slot, :, 2] = original[..., None] * [1, 0, -1]
        y = integrate(base, flip)
        groups = np.zeros((4, 3))
        changed = np.zeros((4, 3))
        for rate, q in enumerate((0, 0.10, 0.25, 0.45)):
            groups[rate] = [0.79, (0.79 + 1 - q) / 2, 0.79]
            for e in (0.25, 0.10, 0.45, 0.05, 0.20):
                # Half of all calls touch the informative observation.
                diff = _difference(e, q)
                groups[rate, 2] += (e - q) * (diff[13:].sum() + diff[12] / 2) / 10
                disagree = (e * (1 - q) + (1 - e) * q) / 10
                changed[rate, 1] += disagree
                changed[rate, 2] += disagree * diff[12:].sum()
        for key, expected in (("groups", groups), ("changed", changed)):
            np.testing.assert_allclose(
                y[key], np.tile(expected, (2, 16, 1, 1)), atol=1e-12, rtol=0
            )

    def test_original_profile_and_field(self):
        base, flip = _zeros(2)
        # One order of one tool uses the recent record only when the past
        # source has at least two extra audit errors. Method zero always ties.
        base[1, 0, 11, 1, :, :, 1] = [1, -1]
        flip[1, 0, 11, 1, :, :, :, :, 1] = np.array([1, -1])[:, None, None]
        y = integrate(base, flip)
        groups = np.full((2, 16, 4, 2), 0.5)
        changed = np.zeros_like(groups)
        for e, f in ((0.25, 0.1), (0.1, 0.25), (0.45, 0.05), (0.05, 0.45), (0.2, 0.2)):
            p = _difference(e, f)[14:].sum() / (5 * 8)
            groups[1, 2, :, 1] += p * (0.5 - f)
            changed[1, 2, :, 1] += p
        np.testing.assert_allclose(y["groups"], groups, atol=1e-12, rtol=0)
        np.testing.assert_allclose(y["changed"], changed, atol=1e-12, rtol=0)

    def test_invalid_votes_or_layout(self):
        base, flip = _zeros(2)
        for a, b in ((base, flip[..., 0]), (base, flip[..., :1]), _zeros(0)):
            with self.assertRaises(ValueError):
                integrate(a, b)
        for x in (base, flip):
            x.flat[0] = 2
            with self.assertRaises(ValueError):
                integrate(base, flip)
            x.flat[0] = 0


if __name__ == "__main__":
    unittest.main()
