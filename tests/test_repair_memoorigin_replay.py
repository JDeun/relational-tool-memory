"""Synthetic alternate pooling and two-bit conditioning checks for R8133."""

import unittest

import numpy as np
from rtm_repair_memoorigin_filter import infer
from rtm_repair_memoorigin_replay import replay


def fixture():
    rng = np.random.default_rng(183)
    flag, errors = rng.integers(2, size=(2, 1024, 8, 4))
    current, obs, reply = rng.integers(2, size=(3, 1024, 8, 2))
    flag[:3] = 0
    errors[:3] = 0
    flag[0] = [0, 1, 0, 1]
    flag[2, :4] = 1
    current[0] = 0
    obs[0] = 0
    reply[0] = [1, 0]

    def reveal(choice):
        return np.take_along_axis(reply, choice, axis=2)

    return dict(
        flag=flag,
        errors=errors,
        current=current,
        obs=obs,
        **infer(flag, errors, current, obs, reveal),
    )


class TestOriginReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = fixture()

    def test_symmetric_evidence_and_ties(self):
        h = self.h
        posterior = replay(h)
        self.assertFalse(np.shares_memory(posterior, h["posterior"]))
        self.assertAlmostEqual(h["common"][0], 0.5)
        np.testing.assert_allclose(h["belief"][0, :, :5], 0.5)
        # Both reports come from one orientation. They cannot be treated
        # as independent reports with an averaged error rate of 1/4.
        expected = np.array([9 * (15**2 + 9**2), 3 * 78, 3 * 78, 1 + 7**2])
        np.testing.assert_allclose(
            posterior[0, :, :5], np.tile(expected / expected.sum(), (8, 5, 1))
        )
        np.testing.assert_array_equal(h["pre"][0], 0)
        np.testing.assert_array_equal(h["choice"][0], 0)
        np.testing.assert_array_equal(h["paths"][0], 2)

    def test_independent_and_shared_marginal_likelihoods(self):
        h = self.h
        replay(h)
        independent = ((15**4 + 9**4) / 2) ** 8
        shared = (15**32 + 9**32) / 2
        split = (15 * 9) ** 16
        self.assertAlmostEqual(h["common"][1], shared / (independent + shared))
        self.assertAlmostEqual(h["common"][2], split / (independent + split))
        np.testing.assert_allclose(h["belief"][1, :, 3], h["belief"][1, :, 2])
        np.testing.assert_allclose(h["belief"][2, :, 3], h["belief"][2, :, 1])
        np.testing.assert_allclose(h["belief"][2, :, 2], 0.5)

    def test_validation_of_probabilities_and_actions(self):
        h = self.h
        for name in ("common", "belief", "posterior", "pre", "choice", "paths"):
            bad = h[name].copy()
            bad.flat[0] = 0 if bad.flat[0] else 1
            with self.subTest(name=name), self.assertRaisesRegex(AssertionError, name):
                replay({**h, name: bad})
        review = h["review"].copy()
        review[0, 0, 0] ^= 1
        with self.assertRaisesRegex(ValueError, "review"):
            replay({**h, "review": review})
        review[0, 0] = 0
        with self.assertRaisesRegex(AssertionError, "paths"):
            replay({**h, "review": review})

    def test_validation_of_public_inputs(self):
        h = self.h
        bad = h["errors"].copy()
        bad[1, 0, 0] = 2
        with self.assertRaisesRegex(ValueError, "errors"):
            replay({**h, "errors": bad})
        with self.assertRaisesRegex(ValueError, "current"):
            replay({**h, "current": h["current"][:, :, 0]})
        with self.assertRaisesRegex(ValueError, "belief"):
            replay({**h, "belief": np.full_like(h["belief"], np.nan)})
