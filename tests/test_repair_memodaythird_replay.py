"""Synthetic reference for diagnostics isolated from the history updates."""

import unittest

import numpy as np
from rtm_repair_memodaythird_replay import check

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from rtm_repair_memodayflow_layer import Flow


@unittest.skipIf(torch is None, "Requires torch")
class ThirdReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(592)
            base = torch.randn(128, 64, 4, 11)
            slots = base.repeat(4, 1, 1, 1, 1)
            for method in range(3):
                changed = slots[method, method::4, :, :, 2:]
                changed.copy_(torch.randn_like(changed))
            previous = torch.randint(4, (128, 64))
            previous[:, 0] = -1
            g = torch.rand(128, 64)
            g[:, :3] = torch.tensor([0.0, 1.0, 0.5])
            weights, states, codes = [], [], []
            for path in range(3):
                net = Flow(8)
                weights.append({k: v.numpy() for k, v in net.state_dict().items()})
                state = net.history(base, previous, "joint")
                states.append(state.flatten(0, 1))
                history = (1 - g[..., None]) * state
                for x in slots:
                    raw = torch.cat(
                        (x, history[:, :, None, :].expand(-1, -1, 4, -1)), dim=-1
                    )
                    codes.append(net.encode(raw).reshape(-1, 16))
                if path == 0:
                    reset = net.encode_order(slots[0], previous, "reset")[0]
                    cls.bad_history = (
                        net.history(slots[0], previous, "joint").flatten(0, 1).numpy()
                    )
            cls.inputs = {
                "slots": slots.numpy(),
                "previous": previous.numpy(),
                "states": torch.stack(states).numpy(),
                "codes": torch.stack([*codes, reset]).numpy(),
                "weights": weights,
                "gate": g.ravel().numpy(),
            }

    def test_all_codes_and_reset(self):
        err = check(**self.inputs)
        self.assertEqual(err.shape, (2,))
        self.assertTrue((err < 2e-6).all())
        codes = self.inputs["codes"]
        np.testing.assert_array_equal(codes[0, 1::64], codes[12, 1::64])
        self.assertFalse(np.array_equal(codes[0], codes[12]))

    def test_third_receipt_in_history_and_arm_swaps_fail(self):
        states = self.inputs["states"].copy()
        states[0] = self.bad_history
        with self.assertRaisesRegex(AssertionError, "internal GRU"):
            check(**{**self.inputs, "states": states})
        slots = self.inputs["slots"].copy()
        slots[[0, 1]] = slots[[1, 0]]
        with self.assertRaisesRegex(AssertionError, "code 0 "):
            check(**{**self.inputs, "slots": slots})
        codes = self.inputs["codes"].copy()
        codes[12] = codes[0]
        with self.assertRaisesRegex(AssertionError, "code 12 "):
            check(**{**self.inputs, "codes": codes})

    def test_thresholds(self):
        states = self.inputs["states"].copy()
        codes = self.inputs["codes"].copy()
        states[1, 1, 0] += 0.002
        codes[11, 85, 0] += 0.004
        errors = check(**{**self.inputs, "states": states, "codes": codes})
        np.testing.assert_allclose(errors, [0.002, 0.004], atol=2e-6)
        states[1, 1, 0] += 0.002
        codes[11, 85, 0] += 0.002
        with self.assertRaisesRegex(AssertionError, "external GRU"):
            check(**{**self.inputs, "states": states})
        with self.assertRaisesRegex(AssertionError, "code 11 "):
            check(**{**self.inputs, "codes": codes})

    def test_bad_gate_and_inputs(self):
        with self.assertRaisesRegex(AssertionError, "code"):
            check(**{**self.inputs, "gate": 1 - self.inputs["gate"]})
        for key, value in (
            ("gate", np.full(8192, np.nan)),
            ("gate", self.inputs["gate"] + 0.5),
            ("slots", self.inputs["slots"][3]),
            ("codes", self.inputs["codes"][:-1]),
            ("weights", self.inputs["weights"][1:]),
            ("previous", self.inputs["previous"].ravel()),
        ):
            with self.assertRaises(ValueError):
                check(**{**self.inputs, key: value})


if __name__ == "__main__":
    unittest.main()
