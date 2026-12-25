"""Independent dense references and synthetic routed endpoints."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_grid_model import BRANCHES, Grid
    from rtm_repair_memodaydory_grid_signal import mix, routes, transform
    from rtm_repair_memodaydory_head_toy import fixture


def params(rng, d):
    def random(*shape):
        return (rng.normal(size=shape) * 0.1).astype(np.float32)

    return {
        "left": random(2, d, 8),
        "right": random(2, 8, d),
        "residual": random(2, d),
        "center": random(2, d),
        "scale": np.array([3.0, 2.0], np.float32),
    }


def normalize(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(norm == 0, 1.0, norm)


@unittest.skipIf(torch is None, "requires torch")
class SignalTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(990476)
        self.h = torch.from_numpy(self.rng.normal(size=(8, 13)).astype(np.float32))
        self.heads = params(self.rng, 13)
        q = np.array([-1.0, -0.7, -0.3, -0.1, 0.0, 0.2, 0.6, 1.0])
        self.signals = {
            "q": q,
            "single": q / 2,
            "bad": q[::-1].copy(),
            "restored": q.copy(),
        }

    def test_dense_projection_reference_and_scale_invariance(self):
        self.h[0].zero_()
        x = normalize(self.h.double().numpy())
        w = self.heads
        outputs = transform(self.h, w)
        for i, v in enumerate(outputs):
            dense = w["left"][i].astype(float) @ w["right"][i].astype(float)
            z = x + w["residual"][i] + (x - w["center"][i]) @ dense
            expected = normalize(z) * w["scale"][i]
            self.assertEqual(v.dtype, torch.float32)
            np.testing.assert_allclose(v.numpy(), expected, atol=1e-6, rtol=1e-6)
            for factor in (1e24, 1e-24):
                scaled = transform(self.h * factor, w)[i]
                torch.testing.assert_close(scaled, v, atol=1e-6, rtol=1e-6)
        for key in ("residual", "center"):
            w[key].fill(0)
        for z in transform(self.h, w):
            self.assertFalse(z[0].any())

    def test_signal_orientation_recovery_and_row_isolation(self):
        signal = self.signals
        saved = self.h.clone()
        result = routes(self.h, self.heads, signal)
        self.assertTrue(torch.equal(saved, self.h))
        self.assertEqual(set(result), set(BRANCHES))
        left, right = result["plus"], result["minus"]
        self.assertTrue(torch.equal(result["positive"], result["reapply"]))
        for name, q in (
            ("positive", signal["q"]),
            ("reverse", -signal["q"]),
            ("single", signal["single"]),
            ("corrected", signal["bad"]),
            ("erase", np.zeros(8)),
        ):
            a = (q[:, None] + 1) * 0.5
            np.testing.assert_allclose(
                result[name].numpy(),
                a * left.numpy() + (1 - a) * right.numpy(),
                atol=3e-7,
                rtol=3e-7,
            )
        other = transform(self.h, {k: v[::-1] for k, v in self.heads.items()})
        self.assertTrue(torch.equal(mix(*other, -signal["q"]), result["positive"]))
        signal["q"][3] = 0
        self.h[3].mul_(-1)
        modified = routes(self.h, self.heads, signal)
        keep = torch.arange(8) != 3
        for k, v in modified.items():
            self.assertTrue(torch.equal(v[keep], result[k][keep]))

    def test_shape_range_and_dtype_guards(self):
        p, m = transform(self.h, self.heads)
        for bad in (
            np.full(8, np.nan),
            np.full(8, -2),
            np.full(8, 1.1),
            np.ones((8, 1)),
            np.full(8, True),
        ):
            with self.assertRaises(ValueError):
                mix(p, m, bad)
        for key, v in self.heads.items():
            with self.assertRaises(ValueError):
                transform(self.h, {**self.heads, key: v.astype(float)})
        with self.assertRaises(ValueError):
            transform(self.h.double(), self.heads)
        with self.assertRaises(ValueError):
            transform(self.h, {**self.heads, "scale": -self.heads["scale"]})

    def test_deployment_path(self):
        cfg, w, ids, loc, _ = fixture(torch.float32, 990441)
        net = Grid(cfg, w, chunk=2)
        heads = params(self.rng, 8)
        out = net.deploy(ids, loc, lambda h: routes(h, heads, self.signals)["positive"])
        only = net.deploy(
            ids, loc, lambda h: mix(*transform(h, heads), self.signals["q"])
        )
        self.assertTrue(torch.equal(out, only))
        self.assertTrue(torch.isfinite(out).all())
