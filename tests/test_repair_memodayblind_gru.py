"""Synthetic CPU comparison of all masked GRU histories with PyTorch."""

import unittest

import numpy as np
from rtm_repair_memodayblind_gru import _mask, check
from rtm_repair_memodayflow_gru import _inputs

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from rtm_repair_memodayflow_layer import Flow


class MaskTest(unittest.TestCase):
    def test_hidden_sources_are_inert(self):
        rng = np.random.default_rng(128)
        x = rng.normal(size=(128, 64, 4, 11))
        previous = rng.integers(4, size=(128, 64))
        previous[:, 0] = -1
        modified = x.copy()
        modified[..., 2:] *= -2
        changed = previous.copy()
        changed[:, 1:] = (changed[:, 1:] + 2) % 4
        base = _inputs(x, previous)
        for path in ("neither", "outcomeOnly"):
            np.testing.assert_array_equal(
                _mask(base, path), _mask(_inputs(modified, previous), path)
            )
        for path in ("neither", "probeOnly"):
            np.testing.assert_array_equal(
                _mask(base, path), _mask(_inputs(x, changed), path)
            )
        # With both sources masked, personal vs prior agreement still remains.
        masked = _mask(base, "neither")
        np.testing.assert_array_equal(masked[..., 11], base[..., 11])
        self.assertEqual(np.count_nonzero(masked), 128 * 63)


@unittest.skipIf(torch is None, "Requires PyTorch")
class BlindGRUTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(57)
            previous = torch.randint(4, (128, 64))
            previous[:, 0] = -1
            x = torch.randn(128, 64, 4, 11)
            x[..., 0] = torch.eye(4)[torch.randint(4, (128, 64))]
            x[..., 1:3] = x[..., 1:3].softmax(2)
            x[..., 3:] = x[:, :, :1, 3:].clone()
            hidden = x.clone()
            hidden[..., 2:] = 0
            nets = [Flow(5) for _ in range(6)]
            cls.weights = [
                {k: v.numpy() for k, v in net.state_dict().items()} for net in nets
            ]
            cls.x = x.numpy()
            cls.previous = previous.numpy()
            histories = [
                nets[0].history(x, previous, "joint"),
                nets[1].history(x, previous, "noFeedback"),
                nets[2].history(hidden, previous, "joint"),
                nets[3].history(hidden, previous, "noFeedback"),
                nets[4].history(x, previous, "joint"),
                nets[5].history(x, previous, "joint"),
                nets[0].history(x, previous, "reset"),
                nets[0].history(x, previous, "wrong"),
            ]
            cls.states = torch.stack(histories).reshape(8, 8192, 16).numpy()

    def test_all_paths_and_maximum(self):
        original = check(self.x, self.previous, self.states, self.weights)
        self.assertLess(original, 2e-6)
        perturbed = self.states.copy()
        perturbed[-1, -1, 2] += 0.002
        self.assertAlmostEqual(
            check(self.x, self.previous, perturbed, self.weights), 0.002, delta=2e-6
        )

    def test_reject_drift_in_each_path(self):
        for i in range(8):
            with self.subTest(path=i):
                perturbed = self.states.copy()
                perturbed[i, 255, 3] += 0.004
                with self.assertRaises(AssertionError):
                    check(self.x, self.previous, perturbed, self.weights)

    def test_reject_bad_timing_and_weights(self):
        bad = self.previous.copy()
        bad[2, 0] = 1
        with self.assertRaises(ValueError):
            check(self.x, bad, self.states, self.weights)
        with self.assertRaises(ValueError):
            check(self.x, self.previous, self.states, self.weights[:-1])
        with self.assertRaises(AssertionError):
            check(self.x, self.previous, self.states, self.weights[::-1])
        with self.assertRaises(ValueError):
            check(
                self.x, self.previous, self.states.reshape(8, 128, 64, 16), self.weights
            )
