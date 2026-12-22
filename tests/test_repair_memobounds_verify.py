import unittest

import numpy as np
import rtm_repair_memobounds_policy as policy
import rtm_repair_memobounds_score as score
import rtm_repair_memobounds_verify as verify
import rtm_repair_memoinfluence_score as previous


def synthetic():
    rng = np.random.default_rng(7458)
    grid = (0.05, 0.2, 0.35)
    return {
        "read": rng.integers(-1, 2, (2, 32, 2, 2, 2, 2), dtype=np.int8),
        "ignore": rng.integers(-1, 2, (2, 32, 2, 2, 2), dtype=np.int8),
        "sim": rng.integers(0, 4, (32, 2, 2)) / 4,
        "groups": np.array([list(range(k, 32, 8)) for k in range(8)]),
        "env": np.array([(a, b) for a in grid for b in grid]),
        "bars": np.full(3, 0.01),
        "passed": np.array([True, False]),
    }


class MemoBoundsVerify(unittest.TestCase):
    def test_rank_polynomial_against_all_worlds(self):
        z = synthetic()
        board = previous.evaluate(z)
        u = verify.decisions(z, board)
        frozen = policy.freeze(z, board)
        verify.ranks._check(frozen, u)
        verify.ranks._check(score.evaluate(frozen), verify.rebuild(u))

    def test_copy_uses_probe_key_for_old_input(self):
        z = synthetic()
        # All priorities tie. The reader always trusts the first result, even
        # when that result has been regenerated using the second response key.
        z["read"][:] = np.array([1, -1])[:, None, None]
        z["ignore"][:] = 0
        z["sim"][:] = 1
        board = np.zeros((9, 8, 2, 2, 6))
        for i, (old, _) in enumerate(z["env"]):
            board[i, ..., :4] = 1 - 0.75 * old
            board[i, ..., 4] = 1 - old
            board[i, ..., 5] = 0.5
        u = verify.decisions(z, {"rate": board})
        y = verify.rebuild(u)
        for i, (old, probe) in enumerate(z["env"]):
            keep = 1 - old
            for j, error in enumerate((0, 1, probe)):
                expected = keep + (old - error) / 4
                np.testing.assert_allclose(u["endpoint"][j, i, ..., :3], expected)
            np.testing.assert_allclose(u["endpoint"][:, i, ..., 3], keep)
            for j, (err, copy) in enumerate(u["mix"]):
                change = (old - err + copy * (err - probe)) / 4
                np.testing.assert_allclose(y["rate"][j, i, ..., :3], keep + change)
        np.testing.assert_allclose(y["bound"][..., 0], 0.05, atol=1e-12, rtol=0)
        np.testing.assert_allclose(y["bound"][..., 1], 0.20, atol=1e-12, rtol=0)

    def test_error_limits(self):
        self.assertEqual(verify._limit([-0.1, 1], [0.3, 0.5]), -1)
        self.assertEqual(verify._limit([0, 0.1], [0, 0.2]), 1)
        self.assertEqual(verify._limit([0, 0.1], [-0.2, 0.3]), 0)
        self.assertAlmostEqual(verify._limit([0.2, 0.3], [-0.4, -0.1]), 1 / 3)
        self.assertAlmostEqual(verify._limit(0.45, -0.05), 0.9)

    def test_mean_worst_omission_and_physical_flags(self):
        endpoint = np.full((3, 9, 8, 2, 2, 4), 0.60)
        endpoint[..., 0] = 0.62
        # Against uniform, the whole gain comes from a single quartet.
        endpoint[:, :, :, 0, 0, 1] = 0.62
        endpoint[:, :, 0, 0, 0, 1] = 0.50
        # Against low similarity, one environment violates the downside limit.
        endpoint[:, 0, :, 0, 0, 2] = 0.64
        # Against keep, a positive but insufficient average.
        endpoint[:, :, :, 0, 0, 3] = 0.615
        y = verify.rebuild({"endpoint": endpoint, "passed": np.array([True, False])})
        self.assertAlmostEqual(y["mean"][0, 0, 0], 0.015)
        self.assertAlmostEqual(y["omit"][0, 0, 0], 0)
        self.assertAlmostEqual(y["worst"][0, 0, 1], -0.02)
        self.assertAlmostEqual(y["mean"][0, 0, 2], 0.005)
        np.testing.assert_array_equal(y["valid"][0, 0], False)
        np.testing.assert_array_equal(y["valid"][0, 1], True)
        np.testing.assert_array_equal(y["valid"][1], False)

    def test_reject_invalid_sources(self):
        z = synthetic()
        board = {"rate": np.zeros((9, 8, 2, 2, 6))}
        with self.assertRaises(AssertionError):
            verify.decisions(z, board)
        for name in ("read", "ignore", "groups", "sim", "env", "passed"):
            with self.subTest(key=name), self.assertRaises(ValueError):
                verify.decisions({**z, name: z[name][:-1]}, board)
