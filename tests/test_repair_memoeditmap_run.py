import unittest

import numpy as np
import rtm_repair_memoeditmap_run as r
import torch
from test_repair_memocenter_layer import Curve, example


class TestTrace(unittest.TestCase):
    @torch.no_grad()
    def test_restored(self):
        phi = np.random.default_rng(8).normal(size=(64, 2, 2, 2, 10))
        rec, _, _ = example(16)
        net = r.layer.Signed(r.layer.base.Joint(8, 10, (3, 6)), torch.ones(10))
        edit = np.random.default_rng(44).normal(size=(64, 2, 2, 10))
        z = r.answers(
            Curve(),
            rec,
            [net] * 3,
            phi,
            r.src.ROWS[:16],
            "cpu",
            np.array([1, 2, 3, 4]),
            np.arange(4),
            edit,
        )
        self.assertEqual(z["contextLogits"].shape, (4, 3, 4, 16, 2))
        np.testing.assert_allclose(
            z["contextSignal"][:, 0]
            + 0.08 * np.clip(z["editLogit"].sum(-1), -1, 1)[..., None],
            z["signals"][..., 3:],
            atol=1e-6,
        )
        self.assertEqual(z["liveStep"].shape, (6, 4, 8))
        self.assertEqual(z["logits"].shape, (4, 29, 16, 2))
        self.assertFalse(z["restoreError"].any())
        self.assertEqual(z["restoreError"].shape, (12, 29))
        np.testing.assert_array_equal(z["logits"][0, 4], z["logits"][1, 4])
        np.testing.assert_array_equal(z["logits"][0, 5], z["logits"][2, 5])
        np.testing.assert_array_equal(z["liveStep"][0], -z["liveStep"][3])
        np.testing.assert_array_equal(z["liveStep"][1], -z["liveStep"][2])
        np.testing.assert_allclose(
            z["liveStep"][0], z["liveStep"][4] + z["liveStep"][5]
        )

    def test_interference(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        mlp = torch.nn.Identity()
        tail = SimpleNamespace(block=SimpleNamespace(mlp=mlp), net=mlp)

        def general(net, tok, device, lines):
            return net(torch.ones(1, 2, 8))[:, -1]

        delta = np.zeros((6, 24, 8))
        delta[0, :, 4] = 3
        delta[1, :, 4] = 3
        delta[4, :, 4] = 3
        with patch("rtm_repair_memopolar_run.general", general):
            v = r.influence(tail, None, "cpu", ["a"] * 24, torch.ones(24, 8), delta)
        np.testing.assert_allclose(v["injectedKL"][1:], 0.0, atol=1.0e-13)
        self.assertTrue((v["injectedKL"][0] > 0).all())
        np.testing.assert_array_equal(v["injectedTop"][0], 4)
        self.assertFalse(mlp._forward_pre_hooks)

    def test_order(self):
        rows = r.src.ROWS
        p = np.random.default_rng(123).random((64, 2, 2, 2, 8))
        x, t = r.read(
            np.concatenate([p[:, :, 0, 0], np.ones((64, 2, 10))], -1), p[:, :, 1], rows
        )
        np.testing.assert_array_equal(x[0], x[1])
        np.testing.assert_array_equal(x[0, 1], -x[2, 1])
        np.testing.assert_array_equal(x[0, 0], -x[4, 0])
        np.testing.assert_array_equal(t, np.tile([1, -1], 512))
