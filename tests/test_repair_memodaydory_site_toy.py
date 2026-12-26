"""Unregistered unit fixtures with no 4B data and no study seeds."""

import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_site_audit as audit
    import rtm_repair_memodaydory_site_toy as toy


@unittest.skipIf(torch is None, "requires torch")
class SiteExercise(unittest.TestCase):
    def test_weak_only_and_tie(self):
        h = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]] * 2)
        w = np.array([1.0, 0.0])
        r = np.array([1.0, 1.0, 0.0, 0.0])
        d = toy.change(h, w, r, 2, 1)
        self.assertEqual(d.nonzero().tolist(), [[1, 0], [5, 0]])
        self.assertAlmostEqual(float(d[1, 0]), 0.025)
        self.assertTrue(torch.equal(-d, toy.change(h, w, r, 2, -1)))
        self.assertTrue(torch.equal(d * 0, toy.change(h, w, r, 2, 0)))
        with self.assertRaises(ArithmeticError):
            audit.validate_update(h.numpy(), -d.numpy(), w, r, 1, 2, 2e-5)

    def test_heads_and_replays(self):
        with patch.object(core, "YN", (1, 2)), patch.object(toy, "PLANS", ((5, 42),)):
            x = toy.panel(torch.float32, (1171, 1172, 1173))
            rows = audit.check(x, "float32", 3)
            self.assertEqual(rows[0]["laterStatesChanged"][0], 0)
            self.assertTrue(rows[0]["exactDeletionAndReplay"])
            x["0_margin"][0, 2, 1] += 1.0
            with self.assertRaises(ArithmeticError):
                audit.check(x, "float32", 3)
            x["answer"][0, 0, 1] += 1.0
            with self.assertRaisesRegex(ArithmeticError, "weights"):
                audit.check(x, "float32", 3)

    def test_scalar(self):
        for dtype in (torch.float32, torch.float64):
            h = torch.arange(24, dtype=dtype).reshape(8, 3) - 9.0
            w = np.array([-1.0, 2.0, 1.0])
            r = np.linspace(-1.0, 1.0, 6)
            d = toy.change(h, w, r, 3, 1)
            name = str(h.numpy().dtype)
            err, ratio = audit.validate_update(
                h.numpy(), d.numpy(), w, r, 1, 3, toy.EPS[name]
            )
            self.assertGreater(ratio, 0)
            self.assertLessEqual(err, toy.EPS[name])
