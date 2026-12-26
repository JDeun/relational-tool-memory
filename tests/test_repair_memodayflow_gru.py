"""Compare recursive NumPy replay against a synthetic CPU PyTorch capture."""

import unittest

import numpy as np
from rtm_repair_memodayflow_gru import verify_gru

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    import rtm_repair_memodayflow_layer as layer


@unittest.skipIf(torch is None, "Requires PyTorch")
class DayFlowGruTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(708)
            shape = (128, 64)
            individual = torch.eye(4)[torch.randint(4, shape)]
            beliefs = torch.randn(*shape, 4, 2).softmax(2)
            local = torch.randn(*shape, 1, 8).expand(-1, -1, 4, -1)
            x = torch.cat((individual[..., None], beliefs, local), dim=3)
            previous = torch.randint(4, shape)
            previous[:, 0] = -1
            cls.previous = previous.flatten().numpy()
            cls.raw = {"slots": x.numpy()}
            states = []
            for path in layer.PATHS:
                net = layer.Flow(9)
                states.append(net.history(x, previous, "joint"))
                for key, value in net.state_dict().items():
                    cls.raw[path + "_" + key.replace(".", "_")] = value.numpy()
            cls.raw["states"] = torch.stack(states).numpy()

    def test_matches_all_three_paths(self):
        errors = verify_gru(self.raw, self.previous)
        self.assertEqual(errors.shape, (3,))
        self.assertTrue((errors < 2e-6).all())
        # There is no next order within these streams to consume the final slots.
        slots = self.raw["slots"].copy()
        slots[:, -1] = 0
        updated = verify_gru({**self.raw, "slots": slots}, self.previous)
        np.testing.assert_array_equal(errors, updated)

    def test_wrong_delay_and_parameter(self):
        wrong = self.previous.reshape(128, 64).copy()
        wrong[:, 1:] = np.roll(wrong[:, 1:], 1, axis=1)
        with self.assertRaises(AssertionError):
            verify_gru(self.raw, wrong.ravel())
        key = "direct_gru_bias_hh_l0"
        with self.assertRaisesRegex(AssertionError, "direct"):
            verify_gru({**self.raw, key: self.raw[key] + 1}, self.previous)
        slots = self.raw["slots"].copy()
        slots[:, :-1] = slots[:, 1:].copy()
        with self.assertRaises(AssertionError):
            verify_gru({**self.raw, "slots": slots}, self.previous)

    def test_stream_boundaries_and_invalid_shapes(self):
        for ix, value in ((64, 0), (63, -1), (67, 4)):
            wrong = self.previous.copy()
            wrong[ix] = value
            with self.assertRaises(ValueError):
                verify_gru(self.raw, wrong)
        with self.assertRaises(ValueError):
            verify_gru(self.raw, self.previous.reshape(128, 64))
        states = self.raw["states"].copy()
        states[0, 3, 0, 4] = 1e-5
        with self.assertRaises(ValueError):
            verify_gru({**self.raw, "states": states}, self.previous)
        for key, bad in (
            ("slots", self.raw["slots"].swapaxes(0, 1)),
            ("states", states.swapaxes(1, 2)),
            ("external_gru_weight_ih_l0", np.full((48, 15), np.nan)),
        ):
            with self.assertRaises(ValueError):
                verify_gru({**self.raw, key: bad}, self.previous)

    def test_path_order_and_maximum_error(self):
        states = self.raw["states"].copy()
        states[1, -1, -1, -1] += 0.002
        raw = {**self.raw, "states": states}
        errors = verify_gru(raw, self.previous)
        self.assertEqual(errors.argmax(), 1)
        self.assertAlmostEqual(errors[1], 0.002, delta=2e-6)
        states[1, -1, -1, -1] += 0.002
        with self.assertRaisesRegex(AssertionError, "external"):
            verify_gru(raw, self.previous)
