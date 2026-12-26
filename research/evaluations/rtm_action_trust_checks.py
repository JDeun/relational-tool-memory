"""Checks for matched observation schedules and separate trust decisions."""

import unittest

import numpy as np
import rtm_action_trust as experiment
import rtm_reversible_hold as hold
import rtm_symmetric_trust as symmetric
import torch


class TrustChecks(unittest.TestCase):
    def test_uninformative_history(self):
        c = np.random.default_rng(78701).random((32, 2, 64))
        r = np.full_like(c, 0.5)
        trace = np.stack([c, c, c, r], -1)
        mask = np.arange(2048) % 2 == 0
        y = np.ones((32, 64))
        self.assertEqual(hold.study(trace, y, mask)["vsIgnore"]["gain"], 0)
        self.assertEqual(symmetric.study(trace, y, mask, "fake")["improvement"]["gain"], 0)

    def test_ignored_history_does_not_steer_actions(self):
        torch.set_num_threads(1)
        rng = torch.Generator().manual_seed(78501)

        def distribution(*shape):
            x = torch.rand(*shape, generator=rng, dtype=torch.float64)
            return x / x.sum(-1, keepdim=True)

        first, other, prior = distribution(3, 7)
        rows = [(distribution(7, 16), distribution(7, 16), 1, 0) for _ in range(64)]
        slots = set(range(1, 64, 8))
        config = (prior, rows, slots, [(0, 0, 3)] * 64, [])

        def simulate(start):
            return experiment.stream((start, *config), 0, lambda i, p: (i + p) % 2)

        (left, a), (right, b) = simulate(first), simulate(other)
        self.assertEqual(a, b)
        np.testing.assert_array_equal(left[0], right[0])
        self.assertGreater(np.max(np.abs(left[1] - right[1])), 1e-8)


if __name__ == "__main__":
    unittest.main()
