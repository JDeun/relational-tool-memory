"""Compare independent replay with synthetic PyTorch selection and readout."""

import unittest

import numpy as np
from rtm_repair_memodayveto_replay import check

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from rtm_repair_memodayflow_layer import Flow


@unittest.skipIf(torch is None, "Requires torch")
class VetoReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(731)
            base = torch.randn(128, 64, 4, 11)
            slots = base.repeat(2, 1, 1, 1, 1)
            changed = slots[0, ::4, :, :, 2:]
            changed.copy_(torch.randn_like(changed))
            decision = torch.rand(4, 8192, 4) > 0.5
            previous = torch.randint(4, (128, 64))
            previous[:, 0] = -1
            g = torch.rand(128, 64)
            g[:, :3] = torch.tensor([0.0, 1.0, 0.5])
            nets = [Flow(8) for _ in range(3)]
            weights = [
                {k: v.numpy() for k, v in net.state_dict().items()} for net in nets
            ]
            states, codes = [], []
            for path, net in enumerate([*nets, nets[0]]):
                state = net.history(base, previous, "reset" if path == 3 else "joint")
                if path < 3:
                    states.append(state.flatten(0, 1))
                history = (1 - g[..., None]) * state
                choose = decision[path, :, 0].reshape(128, 64, 1, 1)
                picked = torch.where(choose, slots[0], slots[1])
                for x in (picked, slots[0], slots[1]):
                    raw = torch.cat(
                        (x, history[:, :, None, :].expand(-1, -1, 4, -1)), dim=-1
                    )
                    codes.append(net.encode(raw).reshape(-1, 16))
            cls.bad_history = (
                nets[0].history(slots[0], previous, "joint").flatten(0, 1).numpy()
            )
            cls.inputs = {
                "slots": slots.numpy(),
                "previous": previous.numpy(),
                "states": torch.stack(states).numpy(),
                "codes": torch.stack(codes).numpy(),
                "decision": decision.numpy(),
                "path_weights": weights,
                "gate": g.ravel().numpy(),
            }

    def test_all_codes_and_reset(self):
        err = check(**self.inputs)
        self.assertEqual(err.shape, (2,))
        self.assertTrue((err < 2e-6).all())
        codes = self.inputs["codes"]
        for arm in (1, 2):
            np.testing.assert_array_equal(codes[arm, 1::64], codes[9 + arm, 1::64])
            self.assertFalse(np.array_equal(codes[arm], codes[9 + arm]))

    def test_only_learn_policy_selects_current_slots(self):
        decision = self.inputs["decision"].copy()
        decision[:, :, 1:] ^= True
        self.assertTrue((check(**{**self.inputs, "decision": decision}) < 2e-6).all())
        # The reset reader has its own learned decision even though it shares
        # weights with the internal path.
        for path in (0, 3):
            flipped = decision.copy()
            flipped[path, :, 0] ^= True
            with self.assertRaisesRegex(AssertionError, f"code {3 * path} "):
                check(**{**self.inputs, "decision": flipped})

    def test_third_receipt_in_history_and_arm_swaps_fail(self):
        states = self.inputs["states"].copy()
        states[0] = self.bad_history
        with self.assertRaisesRegex(AssertionError, "internal GRU"):
            check(**{**self.inputs, "states": states})
        codes = self.inputs["codes"].copy()
        codes[[7, 8]] = codes[[8, 7]]
        with self.assertRaisesRegex(AssertionError, "code 7 "):
            check(**{**self.inputs, "codes": codes})
        codes = self.inputs["codes"].copy()
        codes[11] = codes[2]
        with self.assertRaisesRegex(AssertionError, "code 11 "):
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
            ("slots", self.inputs["slots"][1]),
            ("decision", self.inputs["decision"].astype(int)),
            ("decision", self.inputs["decision"][:, :, :3]),
            ("codes", self.inputs["codes"][:-1]),
            ("path_weights", self.inputs["path_weights"][1:]),
            ("previous", self.inputs["previous"].ravel()),
        ):
            with self.assertRaises(ValueError):
                check(**{**self.inputs, key: value})


if __name__ == "__main__":
    unittest.main()
