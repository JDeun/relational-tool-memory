"""Independent synthetic Torch archives for the R6874 score and live-read audit."""

import unittest

import numpy as np
import rtm_repair_riskwrite_verify as audit
import torch
import torch.nn.functional as F


def model(rng, inputs, j):
    width = 5 + 3 * j
    eps, cap = 1e-5, 2.0 * j

    def draw(*shape):
        return torch.tensor(rng.normal(size=shape), dtype=torch.float32)

    h = draw(24, width).requires_grad_(True)
    gain = 1 + 0.25 * draw(width)
    head, bias = 0.5 * draw(2, width), 0.1 * draw(2)

    def forward(hidden):
        output = F.linear(F.rms_norm(hidden, [width], gain, eps), head, bias)
        return cap * torch.tanh(output / cap) if cap else output

    base = forward(h)
    (grad,) = torch.autograd.grad((base[:, 0] - base[:, 1]).sum(), h)
    h = h.detach()
    live_row = torch.tensor(rng.permutation(24))
    write = 0.075 * draw(24, width)
    live = torch.stack([forward(h[live_row] + sign * write) for sign in (1, -1)], 1)

    test, bad = (torch.from_numpy(inputs[k][j]) for k in ("test", "bad"))
    ids = torch.from_numpy(inputs["row"][j])[:, :, None, :, None]
    hidden = h[ids]
    radius = hidden.norm(dim=-1, keepdim=True) / 20
    d0, d1 = F.normalize(gain * head, dim=1)

    def params():
        return (draw(8, 2), draw(8), draw(2, 8), draw(2))

    def gated(features, layers):
        x, y, rho, std = features.unbind(-1)
        q = torch.stack([1 - rho * 2, std * 4], -1)
        a = torch.tanh(F.linear(q, *layers[:2]))
        b = torch.tanh(F.linear(a, *layers[2:]))
        return x * b[..., 0], y * b[..., 1]

    def paired(delta):
        plus, minus = [forward(hidden + s * delta) for s in (1, -1)]
        return ((plus[..., 0] - plus[..., 1]) - (minus[..., 0] - minus[..., 1])) / 2

    internal, direct, scores = [], [], []
    for _ in range(2):
        original, control = params(), params()
        for out, layer in ((internal, original), (direct, control)):
            out.append(torch.cat([x.flatten() for x in layer]))
        x, y = gated(test, original)
        a, b = gated(bad, original)
        episode = d0 * (x[..., None] * radius)
        relation = -d1 * (y[..., None] * radius)
        delta = episode + relation
        intact = paired(delta)
        predictions = (
            intact,
            (grad[ids] * delta).sum(-1),
            4 * sum(gated(test, control)),
            paired(episode),
            paired(relation),
            paired(radius * (d0 * a[..., None] - d1 * b[..., None])),
            intact,
        )
        scores.append(torch.stack(predictions, -1))
    return {
        "hidden": h.numpy(),
        "head": head.numpy(),
        "bias": bias.numpy(),
        "gain": gain.numpy(),
        "eps": eps,
        "cap": cap,
        "base": base.detach().numpy(),
        "grad": grad.numpy(),
        "liveRow": live_row.numpy(),
        "liveWrite": write.numpy(),
        "live": live.numpy(),
        "ordinaryError": np.linspace(0, 0.002, 6),
        "internal": torch.stack(internal).numpy(),
        "direct": torch.stack(direct).numpy(),
        "scores": torch.stack(scores).numpy(),
    }


class TestRiskWriteVerify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(6874)
        test = rng.uniform(size=(2, 2, 128, 3, 8, 2, 4)).astype(np.float32)
        test[..., :2] = test[..., :2] * 2 - 1
        test[..., 3] *= 0.45
        bad = test.copy()
        bad[..., 2] = 1 - test[..., 2]
        cls.inputs = {
            "test": test,
            "restored": test.copy(),
            "bad": bad,
            "row": rng.integers(24, size=(2, 2, 128, 8)),
        }
        cls.runs = [model(rng, cls.inputs, j) for j in range(2)]

    def test_both_seeds_and_backbones(self):
        result = audit.verify(self.inputs, self.runs)
        self.assertTrue(result["passed"])
        np.testing.assert_array_equal(
            result["sample"], np.linspace(0, 12287, 64, dtype=int)
        )
        self.assertEqual(result["scoreError"].shape, (2, 2, 7))
        self.assertEqual(result["maxOrdinaryError"], 0.002)
        for key in (
            "maxScoreError",
            "maxGradientError",
            "maxLiveError",
            "maxBaseError",
        ):
            self.assertLess(result[key], 1e-5)

    def test_detect_each_corrupted_arm(self):
        for arm in range(7):
            with self.subTest(arm=arm):
                stored = self.runs[1]["scores"].copy()
                flat = stored.reshape(2, -1, 7)
                flat[1, -1, arm] += 0.01
                if arm == 0:
                    flat[1, -1, 6] = flat[1, -1, 0]
                with self.assertRaises(ValueError):
                    audit.verify(
                        self.inputs, [self.runs[0], {**self.runs[1], "scores": stored}]
                    )

    def test_exact_restoration_outside_sample(self):
        restored = self.inputs["restored"].copy()
        restored.reshape(2, -1, 4)[0, 1, 0] += 1e-5
        with self.assertRaises(ValueError):
            audit.verify({**self.inputs, "restored": restored}, self.runs)
        stored = self.runs[0]["scores"].copy()
        stored.reshape(2, -1, 7)[0, 1, 6] += 1e-5
        with self.assertRaises(ValueError):
            audit.verify(
                self.inputs, [{**self.runs[0], "scores": stored}, self.runs[1]]
            )

    def test_reject_invalid_inputs(self):
        invalid = self.inputs["row"].copy()
        invalid.flat[-1] = 24
        for k, v in (("row", invalid), ("bad", self.inputs["bad"][..., :3])):
            with self.assertRaises(ValueError):
                audit.verify({**self.inputs, k: v}, self.runs)
        with self.assertRaises(ValueError):
            audit.verify(self.inputs, self.runs[:1])

    def test_prompt_coverage_bypass_params_and_nonfinite(self):
        packet = self.runs[0]
        duplicate = packet["liveRow"].copy()
        duplicate[1] = duplicate[0]
        live = packet["live"].copy()
        live[1] = live[0]
        write = packet["liveWrite"].copy()
        write[1] = write[0]
        for changes in (
            {"liveRow": duplicate, "live": live, "liveWrite": write},
            {"ordinaryError": np.full(6, 0.0021)},
            {"ordinaryError": np.zeros(5)},
            {"internal": packet["internal"][:, :-1]},
            {"direct": packet["internal"]},
            {"internal": packet["internal"][::-1]},
            {"scores": np.full_like(packet["scores"], np.nan)},
            {"grad": np.zeros_like(packet["grad"])},
        ):
            with self.subTest(keys=list(changes)), self.assertRaises(ValueError):
                audit.verify(self.inputs, [{**packet, **changes}, self.runs[1]])
