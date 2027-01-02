"""Synthetic trust refresh, unchanged profiles and independent Holm tests."""

import unittest
from functools import lru_cache

import numpy as np
import rtm_repair_memoseparaterefresh_policy as p
import rtm_repair_memoseparaterefresh_score as score
import rtm_repair_memoseparaterefresh_verify as v
import test_repair_memoseparaterisk_verify as fixture


@lru_cache(maxsize=1)
def _example():
    _, z, _, x, b, _ = fixture._example()
    a = p.policy(x)
    y = score.evaluate(z, x, b, a)
    return z, x, b, a, y


class Refresh(unittest.TestCase):
    def test_independent_transport(self):
        z, x, b, a, y = _example()
        result = v.verify(z, x, b, a, y)
        self.assertEqual(result["groups"].shape, (2, 16, 5, 4, 17, 6))
        np.testing.assert_allclose(
            result["groups"][..., 5], b["groups"][..., 5], atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(result["calls"], b["calls"], atol=1e-12, rtol=0)
        self.assertEqual(result["againstFixed"].shape, (2, 1))
        self.assertEqual(result["adjusted"].shape, (2, 4))
        self.assertEqual(result["againstDirect"].shape, (2, 5))

    def test_transition(self):
        z, x, b, a, y = _example()
        # Old had four errors and recent had two. With a perfect
        # check, replacing old reverses trust. Checking recent preserves it.
        index = 4 * 13 + 2
        self.assertEqual(a["before"][index], 0)
        np.testing.assert_array_equal(a["after"][index, 0], [2, 0])
        np.testing.assert_array_equal(a["after"][index, 1], [1, 0])
        self.assertFalse(a["use"][index, 4])
        invalid = a["after"].copy()
        invalid[index, 0, 0] = 0
        with self.assertRaisesRegex(AssertionError, "after"):
            v.verify(z, x, b, {**a, "after": invalid}, y)

    def test_profile_invariant_reader(self):
        z, x, _, a, _ = _example()
        # Check using a direct analytical marginal from a reader copying
        # the old slot under a uniform random allocation.
        h = np.arange(2)[None, None, None, None, :, None, None]
        copy = np.broadcast_to(1 - 2 * h, z["vote"].shape)
        groups, calls = v._scores(copy, x, a)
        old = x["rates"][:, :1]
        expected = 1 - old + calls * (old - x["error"]) / 2
        np.testing.assert_allclose(
            groups[..., 4],
            np.broadcast_to(expected[None, None, :, :, None], groups[..., 4].shape),
            rtol=0,
            atol=1e-12,
        )

    def test_holm_and_threshold(self):
        delta = np.full((2, 16, 1), 0.005)
        delta[1, :8] *= -1
        mean, adjusted, passed = v._test(delta, 0.005)
        np.testing.assert_allclose(mean, [[0.005], [0]], atol=1e-15)
        np.testing.assert_array_equal(adjusted, [[2 / 32768], [1]])
        np.testing.assert_array_equal(passed, [True, False])
        _, neutral, empty = v._test(delta * 0, 0.005)
        self.assertEqual(neutral.dtype.kind, "f")
        np.testing.assert_array_equal(neutral, 1)
        np.testing.assert_array_equal(empty, False)
