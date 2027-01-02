"""Exercise receipt order, masking and chronological write pairs."""

import unittest

import numpy as np
import rtm_trust_cause_consecutive as data
import torch


class Consecutive(unittest.TestCase):
    def test_following_check(self):
        flags = np.array([[False, True, False, True, True, False]])
        z = np.zeros((3, 1, 6, 4, 2))
        z[0, 0, :, 0, 1] = np.arange(6)
        prev, past, current = data.contrasts(flags, z)
        np.testing.assert_array_equal(prev, [[-1, -1, -1, 1, 3, 3]])
        np.testing.assert_array_equal(past[..., 0, 1], [[0, 0, 0, 1, 3, 3]])
        np.testing.assert_array_equal(current[0, ..., 0, 1], [[0, 1, 2, 3, 4, 5]])
        z[0, 0, 3, 0, 1] = 10
        _, p, _ = data.contrasts(flags, z)
        np.testing.assert_array_equal(p[:, :4], past[:, :4])
        self.assertEqual(p[0, 4, 0, 1], 10)

    def test_writes(self):
        rng = torch.Generator().manual_seed(1773)
        x = torch.randn((5, 24), generator=rng)
        w = torch.randn((2, 8, 8), generator=rng)
        z = data.fit.writes(x, w)
        torch.testing.assert_close(z[..., 0], x[:, 8:16] @ w[0])
        torch.testing.assert_close(z[..., 1], x[:, 16:] @ w[1])
        for s in (8, 16):
            masked = x.clone()
            masked[:, s : s + 8] = 0
            score = data.fit.net.Reader.score(
                None, data.fit.writes(masked, w), "direct"
            )
            self.assertFalse(score.any())
        torch.testing.assert_close(
            data.fit.writes(x[:, :16], w), data.fit.net.base.write(x[:, :16], w)
        )
