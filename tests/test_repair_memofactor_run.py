import unittest

import numpy as np
import rtm_repair_memofactor_run as r
import torch
from test_repair_memocenter_layer import Curve, example


class TestTrace(unittest.TestCase):
    def test_features(self):
        phi = np.random.default_rng(7).normal(size=(64, 2, 2, 2, 6))
        x, sgn = r.inputs(phi, r.src.ROWS, (0, 0))
        y, _ = r.inputs(phi, r.src.ROWS, (0, 1))
        np.testing.assert_array_equal(x[:, 0], y[:, 0])
        np.testing.assert_array_equal(x[0], x[1])
        np.testing.assert_array_equal(x[0, 1], -x[2, 1])
        np.testing.assert_array_equal(x[0, 0], -x[4, 0])
        np.testing.assert_array_equal(sgn, np.tile([1, -1], 512))

    def test_labels(self):
        rows = r.src.layouts()["trainRows"]
        for world in r.src.WORLDS:
            y, u = r.targets(rows, world)
            np.testing.assert_array_equal(u[:, 0], rows[:, 2] == world[0])
            np.testing.assert_array_equal(u[:, 1], rows[:, 3] == world[1])
            np.testing.assert_array_equal(
                y, world[0] ^ world[1] ^ rows[:, 2] ^ rows[:, 3] ^ rows[:, 4]
            )

    @torch.no_grad()
    def test_restored(self):
        phi = np.random.default_rng(8).normal(size=(64, 2, 2, 2, 10))
        rec, _, _ = example(16)
        net = r.layer.Joint(8, 10, (3, 6))
        z = r.answers(
            Curve(),
            rec,
            [net] * 6,
            phi,
            r.src.ROWS[:16],
            "cpu",
            np.array([1, 2, 3, 4]),
            np.arange(4),
        )
        self.assertEqual(z["liveStep"].shape, (2, 3, 4, 8))
        self.assertEqual(z["logits"].shape, (4, 19, 16, 2))
        self.assertFalse(z["restoreError"].any())
        self.assertEqual(z["restoreError"].shape, (12, 19))
        np.testing.assert_array_equal(z["logits"][:, 6], z["logits"][:, 0])
        self.assertEqual(
            {tuple(t[:2]) for t in z["transitions"]},
            {(i, j) for i, j in np.ndindex(4, 4) if i != j},
        )
        np.testing.assert_array_equal(z["logits"][0, 1], z["logits"][1, 1])
        np.testing.assert_array_equal(z["logits"][0, 2], z["logits"][2, 2])
        np.testing.assert_allclose(
            z["liveStep"][:, 0], z["liveStep"][:, 1] + z["liveStep"][:, 2]
        )

    def test_write_only(self):
        phi = np.random.default_rng(30).normal(size=(64, 2, 2, 2, 17))
        for world in r.src.WORLDS:
            ledger = np.stack([phi[:, s, 0, w] for s, w in enumerate(world)], 1)
            a = r.read(ledger, phi[:, :, 1], r.src.ROWS)
            b = r.inputs(phi, r.src.ROWS, world)
            for i, j in zip(a, b, strict=True):
                np.testing.assert_array_equal(i, j)

    def test_interference(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        mlp = torch.nn.Identity()
        tail = SimpleNamespace(block=SimpleNamespace(mlp=mlp), net=mlp)

        def general(net, tok, device, lines):
            return net(torch.ones(1, 2, 8))[:, -1]

        delta = np.zeros((2, 24, 8))
        delta[1, :, 4] = 3
        with patch.object(r, "general", general):
            v = r.influence(tail, None, "cpu", ["a"] * 24, torch.ones(24, 8), delta)
        np.testing.assert_allclose(v["injectedKL"][0], 0.0, atol=1.0e-13)
        self.assertTrue((v["injectedKL"][1] > 0).all())
        np.testing.assert_array_equal(v["injectedTop"][1], 4)
        self.assertFalse(mlp._forward_pre_hooks)
