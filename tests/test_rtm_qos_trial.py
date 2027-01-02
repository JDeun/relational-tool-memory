import unittest

import numpy as np
import torch
from rtm_qos_memory import Memory
from rtm_qos_trial import MODES, ask, distort, suspect
from rtm_qos_trial import test_block as simulate


class TestPaths(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8)
        self.h = rng.normal(size=(15, 12, 12))
        self.h[0, -1, 3] = np.nan
        self.now = rng.normal(size=(15, 8))
        self.now[0, :] = np.nan
        self.args = [np.arange(15) % 4, np.tile([-1, 1, 1], 5)]
        torch.manual_seed(15)
        self.models = {m: Memory(m).eval().requires_grad_(False) for m in MODES}

    def test_scope(self):
        a = simulate(self.h, self.now, self.models, *self.args)
        b = simulate(self.h, -self.now, self.models, *self.args)
        for k in a:
            if k.endswith("_pick") or k.startswith("past_"):
                np.testing.assert_equal(a[k], b[k])
        self.assertTrue(a["restored_all"].all())
        np.testing.assert_equal(a["restored"], a["learned_inside"])
        np.testing.assert_allclose(
            a["direct_reference"], a["direct_inside"], atol=1e-11
        )
        self.assertTrue(np.isfinite(a["direct_inside"]).all())

    def test_masking(self):
        a = simulate(self.h, self.now, self.models, *self.args)
        change = self.now.copy()
        orig = a["direct_pick"]
        change += 100.0
        change[np.arange(15)[:, None], orig] = ask(self.now, orig)
        b = simulate(self.h, change, self.models, *self.args)
        for k in a:
            if k.startswith("direct_"):
                np.testing.assert_equal(a[k], b[k])
        with self.assertRaises(ValueError):
            ask(self.now, np.zeros((15, 2), dtype=int))

    def test_revision(self):
        zero = np.zeros_like(self.h)
        zero[:, -1, :] = np.nan
        edited = distort(zero, *self.args)
        np.testing.assert_equal(suspect(edited), self.args[0])
        self.assertTrue(np.isnan(edited[:, -1, :]).all())
        self.assertEqual(np.count_nonzero(np.nan_to_num(edited)), len(zero))
