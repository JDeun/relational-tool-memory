"""Read and reverse keys in a small causal network, verifying every stored state."""

import io
import unittest
from contextlib import redirect_stdout

import numpy as np
import rtm_concordance_data as source
import rtm_concordance_run as run
import torch
from test_prefix_intervene import Toy, _tokens


class Frozen(Toy):
    training = False

    def parameters(self):
        return iter(())


class ConcordanceRun(unittest.TestCase):
    def test_training_and_display_isolation(self):
        rng = np.random.default_rng(1)
        t, c, z = [rng.normal(size=(64, 2)) for _ in range(3)]
        v = source.fit(t, c, z)
        for k, val in source.fit(-t[:, ::-1], c, z).items():
            self.assertEqual(val.shape, v[k].shape)
        with self.assertRaises(ValueError):
            source.fit(t[:-1], c[:-1], z[:-1])
        with self.assertRaises(ValueError):
            source.fit(t, c * 0, z)

    def test_mixed_roles_cap_and_key_identity(self):
        signal = torch.full((2, 2, 7), torch.nan, dtype=torch.float64)
        last = torch.full((2, 3), torch.nan)
        old = torch.tensor(
            [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[2.0, 0.0, 0.0], [1.0, 0.0, 1.0]]]
        )
        params = {
            k: torch.tensor(v, dtype=torch.float64)
            for k, v in {
                "normal": [0, 1, 1],
                "size": [1, 1, 1, 1],
                "theta": [1, 0, 0],
                "proxy": [3, 0.1],
                "residual": [0.1, 0.2, 0.3, 0.4],
                "contrast": [1, 0, 0],
            }.items()
        }
        params["heading"] = torch.ones(1, dtype=torch.long)
        block = run.writer(params, torch.tensor([1.0, 0.0, 0.0]), 0.05, last, signal)
        mask = torch.tensor([[True, True, False], [True, True, False]])
        call, _ = block([0, 1], torch.ones((2, 3), dtype=torch.long), mask, old)
        h = torch.tensor([[[1.0, 2.0, 3.0]]]).expand(2, 3, 3).clone()
        mixed = old.clone()
        mixed[1] = mixed[1].flip(0)
        for keys in (mixed, mixed.flip(1), old, old.flip(1)):
            out, _ = call(h, keys, None, mask)
            self.assertTrue(torch.equal(out[:, :-1], h[:, :-1]))
            self.assertTrue(((out - h).norm(dim=-1) <= h.norm(dim=-1) * 0.050001).all())
        torch.testing.assert_close(signal[:, 0, 3], -signal[:, 1, 3])
        torch.testing.assert_close(
            signal[:, 1, 5], -signal[:, 0, 3] - 2 * signal[:, 0, 4]
        )
        with self.assertRaises(ValueError):
            call(h, old + 2, None, mask)

    def test_end_to_end_frozen_toy(self):
        x = source.prior.pack(
            np.array([[f"alpha {i}", f"beta {i}"] for i in range(28)]),
            np.array([f"test {i}" for i in range(112)]).reshape(28, 2, 2),
        )
        x.update(
            practice=np.array([f"practice {i}" for i in range(128)]),
            gradientMask=np.arange(128) % 2 == 0,
        )
        rng = np.random.default_rng(13)
        for name in ("qwen", "gemma"):
            for k, n in (
                ("normal", 3),
                ("size", 4),
                ("residual", 4),
                ("proxy", 2),
                ("theta", 3),
                ("contrast", 3),
            ):
                x[name + k] = rng.random(n)
            x[name + "heading"] = np.array([1, ord("P")])
        net = Frozen()
        with redirect_stdout(io.StringIO()), torch.no_grad():
            meta, v = run.attend(net, _tokens, "qwen", x, [0, 1])
        self.assertTrue(meta["audited"])
        self.assertEqual(v["grad"].shape, (64, 3))
        self.assertEqual(v["roleTrace"].shape, (224, 2, 7))
        np.testing.assert_array_equal(v["roleTrace"][:, 0, 3], -v["roleTrace"][:, 1, 3])
        self.assertFalse(net.block._forward_pre_hooks)
