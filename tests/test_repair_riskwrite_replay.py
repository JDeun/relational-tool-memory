"""Synthetic Torch and finite-difference checks of the independent final read."""

import unittest

import numpy as np
import rtm_repair_riskwrite_replay as replay
import torch
import torch.nn.functional as F


def fixture(cap, dtype=torch.float32, identical=False):
    rng = np.random.default_rng(6862)

    def draw(*shape):
        return torch.tensor(rng.standard_normal(shape), dtype=dtype)

    width = 13
    h = draw(9, width)
    h[0].zero_()
    h[1] *= 0.001
    gain = 1 + 0.3 * draw(width)
    weight = 0.2 * draw(2, width)
    bias = 0.1 * draw(2)
    if identical:
        weight[1] = weight[0]
        bias[1] = bias[0]
    eps = 1e-5

    def forward(x):
        normalized = F.rms_norm(x, (width,), gain, eps)
        raw = F.linear(normalized, weight, bias)
        return cap * torch.tanh(raw / cap) if cap else raw

    h.requires_grad_(True)
    base = forward(h)
    (grad,) = torch.autograd.grad((base[:, 0] - base[:, 1]).sum(), h)
    rows = torch.tensor([7, 0, 3, 1, 7])
    write = 0.15 * draw(len(rows), width)
    live = torch.stack([forward(h[rows] + s * write) for s in (1, -1)], dim=1)
    return {
        "hidden": h.detach().numpy(),
        "gain": gain.numpy(),
        "eps": np.asarray(eps),
        "head": weight.numpy(),
        "bias": bias.numpy(),
        "cap": np.asarray(cap),
        "base": base.detach().numpy(),
        "grad": grad.numpy(),
        "liveRow": rows.numpy(),
        "liveWrite": write.numpy(),
        "live": live.detach().numpy(),
    }


class TestRmsReplay(unittest.TestCase):
    def test_autograd_and_real_signed_writes(self):
        for cap in (0, 1.7):
            for dtype, tolerance in ((torch.float32, 2e-6), (torch.float64, 1e-12)):
                with self.subTest(cap=cap, dtype=dtype):
                    packet = fixture(cap, dtype)
                    check = replay.verify(packet)
                    self.assertTrue(check["passed"])
                    for k in ("maxBaseError", "maxGradientError", "maxLiveError"):
                        self.assertLess(check[k], tolerance)
                    h = packet["hidden"].reshape(3, 3, -1)
                    pred = replay.logits(packet, h)
                    grad = replay.gradient(packet, h)
                    self.assertEqual(pred.dtype, np.float64)
                    self.assertEqual(grad.dtype, np.float64)
                    np.testing.assert_allclose(
                        pred, packet["base"].reshape(3, 3, 2), atol=tolerance, rtol=0
                    )
                    self.assertEqual(grad.shape, h.shape)
                    np.testing.assert_allclose(
                        grad,
                        packet["grad"].reshape(h.shape),
                        atol=tolerance,
                        rtol=tolerance,
                    )

    def test_finite_differences_per_feature(self):
        for cap in (0, 0.75):
            packet = fixture(cap, torch.float64)
            h = packet["hidden"][3]
            delta = 1e-5 * np.eye(h.size)
            plus = replay.logits(packet, h + delta)
            minus = replay.logits(packet, h - delta)
            expected = (plus - minus) @ np.array([1.0, -1.0]) / 2e-5
            np.testing.assert_allclose(
                replay.gradient(packet, h), expected, rtol=1e-8, atol=1e-10
            )

    def test_exact_zero_derivative_and_wrong_zero_reference(self):
        same = fixture(0, identical=True)
        self.assertEqual(replay.verify(same)["maxGradientError"], 0)
        # Capped identical heads can leave a tiny roundoff residue in the
        # Torch matrix product, so test the analytic identity directly.
        clipped = fixture(1.7, identical=True)
        np.testing.assert_array_equal(replay.gradient(clipped, clipped["hidden"]), 0)
        packet = fixture(1.7)
        packet["grad"][0] = 0
        with self.assertRaises(ValueError):
            replay.verify(packet)

    def test_thresholds_apply_to_each_row(self):
        packet = fixture(1.7, torch.float64)
        packet["base"][0, 0] += 0.00199
        packet["live"][1, 1, 1] -= 0.00199
        packet["grad"][-1] *= 1.00009
        self.assertTrue(replay.verify(packet)["passed"])
        for key in ("base", "grad", "live", "liveWrite", "gain"):
            with self.subTest(key=key):
                bad = packet[key].copy()
                if key == "grad":
                    bad[-1] *= 1.00002
                else:
                    bad[-1] += 0.1
                with self.assertRaises(ValueError):
                    replay.verify({**packet, key: bad})
        with self.assertRaises(ValueError):
            replay.verify({**packet, "live": packet["live"][:, ::-1]})

    def test_reject_bad_shapes_values_and_indices(self):
        packet = fixture(0)
        for k, value in (
            ("hidden", packet["hidden"][:0]),
            ("eps", -1e-5),
            ("eps", 0),
            ("cap", -0.75),
            ("cap", [0]),
            ("head", packet["head"].T),
            ("bias", [0.0]),
            ("gain", packet["gain"][None]),
            ("liveRow", np.array([], dtype=int)),
            ("liveRow", packet["liveRow"].astype(float)),
            ("liveRow", np.array([7, 0, -1, 1, 7])),
            ("liveRow", np.array([7, 0, 9, 1, 7])),
            ("liveWrite", packet["liveWrite"][:1]),
            ("live", packet["live"][:, 0]),
            ("grad", packet["grad"][:1]),
            ("base", packet["base"][:, :1]),
        ):
            with self.subTest(k=k), self.assertRaises(ValueError):
                replay.verify({**packet, k: value})
        for key in packet:
            with self.subTest(key=key):
                bad = np.asarray(packet[key], dtype=np.float64).copy()
                bad.flat[0] = np.inf
                with self.assertRaises(ValueError):
                    replay.verify({**packet, key: bad})
                with self.assertRaises(ValueError):
                    replay.verify({k: v for k, v in packet.items() if k != key})
