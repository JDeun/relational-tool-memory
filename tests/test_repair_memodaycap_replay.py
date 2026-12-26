"""Exercise all nineteen bounded-reader interventions using synthetic weights."""

import unittest

import numpy as np
from rtm_repair_memodaycap_replay import check

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from rtm_repair_memodayflow_layer import Flow
    from rtm_repair_memodaytune_layer import Gate


@unittest.skipIf(torch is None, "Requires torch")
class CapReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(802)
            x = torch.randn(128, 64, 4, 11)
            previous = torch.randint(4, (128, 64))
            previous[:, 0] = -1
            s = torch.rand(128, 64)
            s[:, :5] = torch.tensor([0, 0.25, 1 / 3, 0.5, 1])
            s[:, -1] = 0.7
            weights, learned, states, codes, strengths = [], [], [], [], []
            for i in range(3):
                net, model = Flow(8), Gate()
                weights.append({k: v.numpy() for k, v in net.state_dict().items()})
                learned.append({k: v.numpy() for k, v in model.state_dict().items()})
                state = net.history(x, previous, "joint")
                states.append(state.flatten(0, 1))
                u = model(x, state, s)
                # Alternate derivation by interpolation toward the maximum.
                upper = torch.where(s < 1 / 3, 4 * s - 3 * s * s, 1.0)
                bounded = torch.lerp(s, upper, u)
                fixed = (2 * s + upper) / 3
                masks = [bounded, torch.zeros_like(s), torch.ones_like(s), s, fixed]
                if i == 0:
                    lag = torch.roll(bounded, 1, 1)
                    lag[:, 0] = 0
                    masks.append(lag)
                masks.append(u)
                for g in masks:
                    strengths.append(g.ravel())
                    past = state * (1 - g[..., None])
                    raw = torch.cat(
                        (x, past[:, :, None, :].expand(-1, -1, 4, -1)), dim=-1
                    )
                    codes.append(net.encode(raw).reshape(-1, 16))
            cls.inputs = {
                "slots": x.numpy(),
                "previous": previous.numpy(),
                "states": torch.stack(states).numpy(),
                "codes": torch.stack(codes).numpy(),
                "weights": weights,
                "gate": s.ravel().numpy(),
                "learned": learned,
                "strengths": torch.stack(strengths).numpy(),
            }

    def test_bounded_fixed_and_unrestricted(self):
        errors = check(**self.inputs)
        self.assertEqual(errors.shape, (3,))
        self.assertTrue((errors < 2e-6).all())
        s = self.inputs["strengths"]
        for arm, u in ((0, 6), (7, 12), (13, 18)):
            np.testing.assert_array_equal(s[arm, ::64], 0)
            np.testing.assert_array_equal(s[arm + 4, ::64], 0)
            self.assertTrue((s[u, ::64] > 0).all())
            np.testing.assert_allclose(s[arm + 4, 1:5], [0.4375, 5 / 9, 2 / 3, 1.0])
            self.assertNotEqual(s[arm, 1], s[arm + 4, 1])
            np.testing.assert_array_equal(s[arm, 4::64], 1)

    def test_lag_starts_at_zero(self):
        s = self.inputs["strengths"].copy()
        self.assertTrue((s[5, ::64] == 0).all())
        np.testing.assert_array_equal(s[5, 1:64], s[0, :63])
        s[5] = np.roll(s[0], 1)
        with self.assertRaisesRegex(AssertionError, "strength 5 "):
            check(**{**self.inputs, "strengths": s})

    def test_reject_drift_and_swapped_controls(self):
        for key, idx, delta in (
            ("states", (2, 65, 3), 0.004),
            ("codes", (18, 246, 1), 0.006),
            ("strengths", (7, 64), 0.006),
        ):
            x = self.inputs[key].copy()
            x[idx] += delta
            with self.assertRaises(AssertionError):
                check(**{**self.inputs, key: x})
        s = self.inputs["strengths"].copy()
        s[[13, 17]] = s[[17, 13]]
        with self.assertRaisesRegex(AssertionError, "strength"):
            check(**{**self.inputs, "strengths": s})
        with self.assertRaisesRegex(AssertionError, "strength"):
            check(**{**self.inputs, "learned": self.inputs["learned"][::-1]})

    def test_separate_errors(self):
        args = dict(self.inputs)
        for key, idx, delta in (
            ("states", (1, 18, 0), 0.002),
            ("codes", (3, 48, 7), 0.004),
            ("strengths", (10, 1), 0.0045),
        ):
            args[key] = args[key].copy()
            args[key][idx] += delta
        np.testing.assert_allclose(check(**args), [0.002, 0.004, 0.0045], atol=2e-6)

    def test_invalid_shapes_and_values(self):
        for key, replacement in (
            ("gate", np.full(8192, np.nan)),
            ("strengths", self.inputs["strengths"] + 0.1),
            ("previous", self.inputs["previous"].ravel()),
            ("codes", self.inputs["codes"][1:]),
            ("learned", self.inputs["learned"] * 2),
        ):
            with self.assertRaises(ValueError):
                check(**{**self.inputs, key: replacement})


if __name__ == "__main__":
    unittest.main()
