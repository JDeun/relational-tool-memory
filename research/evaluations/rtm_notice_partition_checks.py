"""Partition symmetry, online timing and numerical equivalence of the pooled control."""

import unittest

import numpy as np
import rtm_notice_partition as trial


class PartitionChecks(unittest.TestCase):
    def test_no_information(self):
        early = np.full((3, 8, 4, 8), 0.5)
        final = np.full(early.shape[:-1], 0.5)
        parts, mix = trial.model(early, final)
        np.testing.assert_allclose(mix, np.broadcast_to(trial.PRIOR, mix.shape), atol=1e-12, rtol=0)
        for h in parts.values():
            np.testing.assert_allclose(h, 0.5, rtol=0, atol=1e-12)

    def test_equivariance(self):
        rng = np.random.default_rng(80502)
        x = rng.random((10, 8, 4, 8))
        end = rng.random(x.shape[:-1])
        parts, mix = trial.model(x, end)
        p = [3, 0, 1, 2]
        perm, _ = trial.model(x[:, :, p], end[:, :, p])
        np.testing.assert_allclose(parts["learned"][:, :, p], perm["learned"], atol=1e-12, rtol=0)
        full = trial.peers.beliefs(x, end, tempered=True, conditional=True)
        np.testing.assert_allclose(parts["pooled"], full["both"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(mix.sum(-1), 1, atol=1e-12, rtol=0)

    def test_causal(self):
        rng = np.random.default_rng(80503)
        early = rng.random((16, 8, 4, 8))
        end = rng.random(early.shape[:-1])
        original, prior = trial.model(early, end)
        early[:, :, 1] = 1 - early[:, :, 1]
        end[:, 3:] = 0
        changed, revised = trial.model(early, end)
        np.testing.assert_array_equal(prior[:, :4], revised[:, :4])
        for k, v in original.items():
            np.testing.assert_array_equal(v[:, :4, 1], changed[k][:, :4, 1])
        self.assertTrue(np.any(prior[:, 4] != revised[:, 4]))


if __name__ == "__main__":
    unittest.main()
