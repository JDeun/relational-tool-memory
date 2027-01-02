import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
import rtm_repair_memoquotaseed_run as r
import torch
from test_repair_memoquotaact_run import Char, Tiny


class Paired(unittest.TestCase):
    def test_small_model(self):
        torch.set_num_threads(1)
        net = Tiny().eval().requires_grad_(False)
        view = r.p.public(r.p.report()[1])
        view["general"] = ["word"]
        with redirect_stdout(StringIO()):
            z = r.collect(
                net, Char(), view, "cpu", r.Memory, r.positions, seed=r.p.SEEDS
            )
        self.assertEqual(z["pred"].shape, (3, 2, 64, 10, 2))
        self.assertEqual(z["initial"].shape, (3, 2, 2, 64))
        self.assertEqual(len(np.unique(z["initial"].reshape(12, 64), axis=0)), 3)
        np.testing.assert_array_equal(z["loss"][:, 0, :, 0], z["loss"][:, 1, :, 0])
        np.testing.assert_array_equal(z["generalError"], 0)
        np.testing.assert_array_equal(z["restoreError"], 0)
        self.assertFalse(net.lm_head._forward_pre_hooks)
        with self.assertRaises(ValueError):
            r.collect(net, Char(), view, "cpu", r.Memory, r.positions, seed=(7, 8, 9))
