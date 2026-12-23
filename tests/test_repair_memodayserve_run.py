"""Independent cache forks must preserve both source and question order."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from rtm_prefix_cache import tensors
from rtm_repair_memodayserve_run import direct, fork


class CheckFork(unittest.TestCase):
    def test_independent_per_source(self):
        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        state = SimpleNamespace(
            layers=[
                SimpleNamespace(keys=x, values=x + 10),
                SimpleNamespace(conv_states={0: x + 20}, recurrent_states=[x + 30]),
            ]
        )
        for n in (1, 4):
            clone = fork(state, n)
            self.assertEqual(len(tensors(clone)), 4)
            for k, v in tensors(state).items():
                branch = tensors(clone)[k]
                expected = torch.cat([v[0:1]] * n + [v[1:2]] * n)
                self.assertTrue(torch.equal(branch, expected))
                branch[0].zero_()
                self.assertTrue(torch.equal(branch[1:], expected[1:]))
                self.assertTrue(torch.equal(v[0], expected[0]))

    def test_cpu_reader(self):
        pairs = np.arange(8).reshape(4, 2)
        for batch in (True, False):
            for bit in (0, 1):
                pred, done, cost = direct(pairs, bit, batch)
                np.testing.assert_array_equal(pred, pairs[:, bit])
                self.assertTrue((np.diff(done) >= 0).all())
                self.assertGreater(done[0], 0)
                self.assertGreaterEqual(cost, 0)
                self.assertFalse(np.shares_memory(pred, pairs))
