"""Synthetic torch reference for the causal state and eleven encoded paths."""

import unittest

import numpy as np
from rtm_repair_memodayalarm_replay import check

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from rtm_repair_memodayflow_layer import Flow


@unittest.skipIf(torch is None, "Requires torch")
class AlarmReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(367)
            x = torch.randn(128, 64, 4, 11)
            previous = torch.randint(4, (128, 64))
            previous[:, 0] = -1
            g = torch.rand(128, 64)
            g[:, 0] = 0
            lag = torch.roll(g, 1, 1)
            lag[:, 0] = 0
            weights, states, codes = [], [], []
            for i in range(3):
                net = Flow(8)
                weights.append({k: v.numpy() for k, v in net.state_dict().items()})
                state = net.history(x, previous, "joint")
                states.append(state.flatten(0, 1))
                strengths = [g, torch.zeros_like(g), torch.ones_like(g)]
                if i == 0:
                    strengths.extend([torch.full_like(g, 0.1), lag])
                for mask in strengths:
                    z = (1 - mask[..., None]) * state
                    combined = torch.cat(
                        (x, z[:, :, None, :].expand(-1, -1, 4, -1)), dim=-1
                    )
                    codes.append(net.encode(combined).reshape(-1, 16))
            cls.args = {
                "slots": x.numpy(),
                "previous": previous.numpy(),
                "states": torch.stack(states).numpy(),
                "codes": torch.stack(codes).numpy(),
                "weights": weights,
                "gate": g.flatten().numpy(),
            }

    def test_all_paths(self):
        errors = check(**self.args)
        self.assertEqual(errors.shape, (2,))
        self.assertTrue((errors < 2e-6).all())

    def test_faults(self):
        for field, index, increment in (
            ("states", (1, 65, 2), 0.004),
            ("codes", (10, 99, 2), 0.006),
        ):
            x = self.args[field].copy()
            x[index] += increment
            with self.assertRaises(AssertionError):
                check(**{**self.args, field: x})
        wrong = self.args["codes"].copy()
        wrong[[3, 4]] = wrong[[4, 3]]
        with self.assertRaisesRegex(AssertionError, "code 3 "):
            check(**{**self.args, "codes": wrong})
        with self.assertRaisesRegex(AssertionError, "code 0 "):
            check(**{**self.args, "gate": np.roll(self.args["gate"], 1)})

    def test_two_independent_tolerances(self):
        states = self.args["states"].copy()
        states[0, 3, 0] += 0.002
        codes = self.args["codes"].copy()
        codes[2, 5, 0] += 0.004
        errors = check(**{**self.args, "states": states, "codes": codes})
        np.testing.assert_allclose(errors, [0.002, 0.004], rtol=0, atol=2e-6)

    def test_invalid_capture(self):
        for field, value in (
            ("gate", self.args["gate"] + 1),
            ("gate", np.full(8192, np.nan)),
            ("previous", self.args["previous"].ravel()),
            ("states", self.args["states"][1:]),
            ("weights", self.args["weights"][:-1]),
        ):
            with self.assertRaises(ValueError):
                check(**{**self.args, field: value})


if __name__ == "__main__":
    unittest.main()
