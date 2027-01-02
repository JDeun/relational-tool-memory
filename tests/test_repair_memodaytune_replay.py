"""Synthetic Torch reference for learned switches, hard and lag controls."""

import unittest

import numpy as np
from rtm_repair_memodaytune_replay import check

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from rtm_repair_memodayflow_layer import Flow
    from torch import nn


@unittest.skipIf(torch is None, "Requires torch")
class TuneReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(288)
            x = torch.randn(128, 64, 4, 11)
            previous = torch.randint(4, (128, 64))
            previous[:, 0] = -1
            g = torch.rand(128, 64)
            g[:, 0] = 0
            g[:, 1:4] = torch.tensor([0.5e-12, 1e-12, 2e-12])
            weights, learned, states, codes, strengths = [], [], [], [], []
            for i in range(3):
                net = Flow(8)
                weights.append({k: v.numpy() for k, v in net.state_dict().items()})
                state = net.history(x, previous, "joint")
                states.append(state.flatten(0, 1))
                gates = []
                for signal in (g, torch.zeros_like(g)):
                    model = nn.Sequential(
                        nn.Linear(37, 16), nn.SiLU(), nn.Linear(16, 1)
                    )
                    learned.append(
                        {
                            "hidden." + k: v.numpy()
                            for k, v in model.state_dict().items()
                        }
                    )
                    raw = torch.cat(
                        (
                            x[..., :, :3].flatten(-2),
                            x[..., 0, 3:],
                            state,
                            signal[..., None],
                        ),
                        dim=-1,
                    )
                    gates.append(torch.sigmoid(model(raw).squeeze(-1)))
                masks = [
                    gates[0],
                    torch.zeros_like(g),
                    torch.ones_like(g),
                    g,
                    (g > 1e-12).float(),
                ]
                if i == 0:
                    lag = torch.roll(gates[0], 1, 1)
                    lag[:, 0] = 0
                    masks.append(lag)
                masks.append(gates[1])
                for strength in masks:
                    strengths.append(strength.flatten())
                    history = (1 - strength[..., None]) * state
                    features = torch.cat(
                        (x, history[:, :, None, :].expand(-1, -1, 4, -1)), dim=-1
                    )
                    codes.append(net.encode(features).reshape(-1, 16))
            cls.inputs = {
                "slots": x.numpy(),
                "previous": previous.numpy(),
                "states": torch.stack(states).numpy(),
                "codes": torch.stack(codes).numpy(),
                "weights": weights,
                "gate": g.flatten().numpy(),
                "learned": learned,
                "strengths": torch.stack(strengths).numpy(),
            }

    def test_all_nineteen(self):
        errors = check(**self.inputs)
        self.assertEqual(errors.shape, (3,))
        self.assertTrue((errors < 2e-6).all())
        np.testing.assert_array_equal(self.inputs["strengths"][5, ::64], 0)
        np.testing.assert_array_equal(self.inputs["strengths"][4, 1:4], [0, 0, 1])

    def test_reject_drift(self):
        for key, idx, error in (
            ("states", (2, 36, 1), 0.004),
            ("codes", (18, 291, 2), 0.006),
            ("strengths", (7, 395), 0.006),
        ):
            modified = self.inputs[key].copy()
            modified[idx] += error
            with self.assertRaises(AssertionError):
                check(**{**self.inputs, key: modified})

    def test_lag_does_not_cross_stream_boundary(self):
        strengths = self.inputs["strengths"].copy()
        strengths[5] = np.roll(strengths[0], 1)
        with self.assertRaisesRegex(AssertionError, "strength 5 "):
            check(**{**self.inputs, "strengths": strengths})

    def test_unused_signal_coefficient_and_swapped_models(self):
        learned = [dict(weights) for weights in self.inputs["learned"]]
        w = learned[5]["hidden.0.weight"].copy()
        w[:, -1] += 100
        learned[5]["hidden.0.weight"] = w
        self.assertTrue((check(**{**self.inputs, "learned": learned}) < 2e-6).all())
        learned[2], learned[3] = learned[3], learned[2]
        with self.assertRaisesRegex(AssertionError, "strength"):
            check(**{**self.inputs, "learned": learned})

    def test_three_tolerances(self):
        args = dict(self.inputs)
        for key, idx, error in (
            ("states", (1, 36, 1), 0.002),
            ("codes", (18, 291, 2), 0.004),
            ("strengths", (7, 395), 0.0035),
        ):
            args[key] = args[key].copy()
            args[key][idx] += error
        np.testing.assert_allclose(check(**args), [0.002, 0.004, 0.0035], atol=2e-6)

    def test_bad_shapes_or_values(self):
        for key, replacement in (
            ("gate", np.full(8192, np.nan)),
            ("strengths", self.inputs["strengths"][:-1]),
            ("learned", self.inputs["learned"][:-1]),
            ("previous", self.inputs["previous"].ravel()),
        ):
            with self.assertRaises(ValueError):
                check(**{**self.inputs, key: replacement})
