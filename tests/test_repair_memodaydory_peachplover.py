import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodaydory_peachplover as x
import torch


class Trace(unittest.TestCase):
    def test_read(self):
        s = torch.arange(72, dtype=torch.float64).reshape(3, 4, 3, 2)
        q = s[:, :, :, 1].clone()
        old = s.clone()
        par = {"origin": np.zeros(8), "spread": np.ones(8), "unit": np.ones(8)}
        v = x.inject(s, q, np.arange(8), par)
        np.testing.assert_allclose(
            v, x.w.read(s, q).numpy().reshape(3, 8) + np.arange(8)
        )
        self.assertTrue(torch.equal(s, old))

    def test_missing(self):
        prob = np.array([[[0.1, 0.7, 0.2], [0.1, 0.5, 0.4]]])
        trace = x.carry(np.zeros(8), prob, SimpleNamespace(z=np.array([0])))
        self.assertEqual(trace[1], 1.0)
        self.assertEqual(trace[2], 0.0)
        self.assertLess(trace[0], 0.0)
        with self.assertRaises(ValueError):
            x.carry(np.zeros(8), prob, SimpleNamespace(z=np.array([2])))
