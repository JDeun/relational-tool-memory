"""Synthetic R6552 inversion and chronological channel replay tests."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import rtm_repair_drift_channels as channels
import rtm_repair_drift_run as run
import torch


def encoded(u, r):
    combined = (u + r) / (1 + u * r)
    return np.column_stack((combined - r, r))


class ChannelInversionTest(unittest.TestCase):
    def test_individual_evidence_and_joint_sum(self):
        u = np.array([1.0, -1.0, 0.0, 0.5, 0.25, -0.75])
        r = np.array([0.25, 0.75, 0.5, 0.0, -0.25, -0.5])
        parts = encoded(u, r)
        copy = parts.copy()
        arms = channels.alternatives(parts)
        self.assertEqual(channels.RULES, ("relation", "individual", "sum"))
        self.assertEqual(arms.shape, (3, len(u), 2))
        np.testing.assert_array_equal(arms[0, :, 0], 0)
        np.testing.assert_array_equal(arms[0, :, 1], r)
        np.testing.assert_allclose(arms[1, :, 0], u, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(arms[1, :, 1], 0)
        np.testing.assert_array_equal(arms[2, :, 0], arms[2, :, 1])
        np.testing.assert_array_equal(arms[2].sum(-1), parts.sum(-1))
        np.testing.assert_array_equal(channels.alternatives(-parts), -arms)
        np.testing.assert_array_equal(parts, copy)

    def test_noninvertible_or_impossible_evidence(self):
        for pair in ((0, 1), (0, -1), (0, 1 - 1e-13), (1.1, 0), (np.nan, 0)):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                channels.alternatives(np.array([pair], float))
        near = channels.alternatives(np.array([[0.0, 1 - 1e-9]]))
        np.testing.assert_array_equal(near[1], 0)


class ChannelReplayTest(unittest.TestCase):
    @staticmethod
    def replay(parts, ticket, observed, weight):
        # Stub model, file and scoring dependencies. Use the actual channels
        # branch, including its three gathers, ticket concatenation and undo.
        payloads = {
            6412: {"part": parts},
            6517: {"scale": np.ones(1)},
            6532: {},
            6533: {},
            6536: {"ticket": ticket, "observed": observed, "gate": [None]},
            6546: {"weight": weight[None, None]},
            6552: {"arms": channels.alternatives(parts)},
        }
        path = MagicMock()
        path.exists.return_value = False
        path.with_suffix.return_value = path
        path.__truediv__.return_value = path
        path.read_text.return_value = '{"revision":"mock","cost":{}}'
        src = SimpleNamespace(MODELS={"qwen": 6533}, REG="", path=lambda *_: path)
        io = SimpleNamespace(load=lambda _, k: payloads[k], save=MagicMock())
        net = SimpleNamespace(training=False, parameters=lambda: ())
        reader = SimpleNamespace(reader=lambda *_: (net, None, "mock", None))
        adapter = SimpleNamespace(TwoWrites=lambda *_: None)
        old = SimpleNamespace(
            cap=SimpleNamespace(read=reader),
            old=SimpleNamespace(FIELDS=(), adapter=adapter),
            build=lambda *_: ({"logits": np.zeros(1)}, torch.zeros(1)),
            balance=lambda x: x,
        )
        prev = SimpleNamespace(
            route=lambda *_: None, SEEDS=(11, 12), loaded=lambda _, s: (s, None)
        )

        def evaluate(*args):
            seed, _, bank = args[-3:]
            x = bank.numpy()
            # Each readout carries distinct channel, source and seed indices.
            margin = x[..., 0, 0] + x[..., 1, 1] + seed
            external = np.stack([x[..., 1, 0] - seed, x[..., 0, 1] + seed])
            return {"margin": margin, "external": external}, {}

        with (
            patch.multiple(
                run,
                src=src,
                io=io,
                PINS={k: k for k in payloads},
                old=old,
                prev=prev,
                evaluate=evaluate,
            ),
            patch.object(torch, "set_num_threads"),
            patch("builtins.print"),
        ):
            run.run("qwen", None, path, path, channels=True)
        io.save.assert_called_once()
        _, meta, arrays = io.save.call_args.args
        return meta, arrays

    def test_invert_before_weight_and_preserve_rule_seed_and_time(self):
        rng = np.random.default_rng(1724)
        u = np.array([0.75, -0.5, 0.25, -0.125])
        r = np.array([0.5, 0.875, -0.25, 0.25])
        parts = encoded(u, r)
        ticket = np.stack([rng.permutation(48) for _ in range(4)]).reshape(2, 2, 48)
        observed = rng.integers(len(u), size=(2, 2, 2, 48, 2))
        w = rng.choice([-1, -0.5, 0, 0.25, 1], size=observed.shape)
        meta, results = self.replay(parts, ticket, observed, w)
        self.assertEqual(meta["run"], 6553)
        self.assertEqual(meta["registration"], channels.REG)
        zero = np.zeros_like(w)
        half = (parts.sum(-1)[observed] * w) / 2
        expected = ((zero, r[observed] * w), (u[observed] * w, zero), (half, half))
        self.assertEqual(results["margin"].shape, (2, 3, *w.shape[:-1]))
        self.assertEqual(results["external"].shape, (2, 2, 3, *w.shape[:-1]))
        for seed in (0, 1):
            for rule, (episode, relation) in enumerate(expected):
                margin = episode[..., 0] + relation[..., 1] + seed
                ext = np.stack([episode[..., 1] - seed, relation[..., 0] + seed])
                np.testing.assert_allclose(
                    results["margin"][seed, rule], margin, rtol=0, atol=1e-14
                )
                np.testing.assert_allclose(
                    results["external"][seed, :, rule], ext, rtol=0, atol=1e-14
                )


if __name__ == "__main__":
    unittest.main()
