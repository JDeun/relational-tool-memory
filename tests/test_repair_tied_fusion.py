"""Independent synthetic checks of the shared write and its direct controls."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_drift_run as replay
import rtm_repair_equivariant_run as train
import rtm_repair_ordered_run as ordered
import rtm_repair_tied_fusion as fusion
import torch
from torch import nn


def scalar_features(f, histories, margin, mode, mask):
    (e1, r1), (e2, r2) = histories
    x, y = e1 + r1, e2 + r2
    blank = mask and x * y < 0
    left = [z * (e1 + e2) / 2 for z in f[0]]
    right = [z * (r1 + r2) / 2 for z in f[1]]
    if mode == 0:
        interactions = left + right
        difference = [(e1 - e2) / 2, (r1 - r2) / 2]
    elif mode == 1:
        interactions = [left[j] + right[j] for j in range(6)]
        difference = [(x - y) / 2]
    else:
        interactions = [(f[0, j] + f[1, j]) * (x + y) / 4 for j in range(6)]
        difference = [(x - y) / 2]
    if blank:
        interactions = [0] * len(interactions)
    return interactions + difference + [margin]


class TiedFusionTest(unittest.TestCase):
    def setUp(self):
        self.f = torch.arange(1, 49, dtype=torch.float64).reshape(4, 2, 6) / 8
        self.parts = torch.tensor(
            [
                [[0.75, -0.25], [0.25, -0.75]],
                [[0.125, 0.5], [0.25, -0.125]],
                [[0.5, -0.5], [0.25, -0.5]],
                [[-0.25, -0.5], [0.125, -0.5]],
            ],
            dtype=torch.float64,
        )
        self.base = torch.tensor([0.25, -0.25, 0.5, -1.0], dtype=torch.float64)

    def test_clipped_focus_changes_only_last_feature(self):
        z = np.array([0, 0.5, -6, 7])
        original = self.f.clone()
        for soft in (False, True):
            result = fusion.focus(self.f, z, soft)
            expected = self.f.numpy().copy()
            clipped = np.clip(z, -3, 3)
            expected[..., 4] = clipped[:, None]
            expected[..., 5] = np.tanh(clipped[:, None] * (0.5 if soft else 2))
            np.testing.assert_allclose(result.numpy(), expected, rtol=0, atol=1e-15)
            np.testing.assert_array_equal(fusion.focus(self.f, None, soft)[..., 4:], 0)
        self.assertTrue(torch.equal(original, self.f))

    def test_all_encodings_against_scalar_formulas(self):
        self.assertEqual(
            fusion.ARMS,
            ("separate", "separateSoft", "product", "productSoft", "sum", "sumSoft"),
        )
        self.assertEqual(fusion.PRIMARY, 5)
        for arm in range(6):
            encode = fusion.encoder(arm)
            f = fusion.focus(self.f, [0.2, -0.75, 1.2, 2.0], arm % 2)
            for mask in (False, True):
                with self.subTest(arm=arm, mask=mask):
                    expected = np.array(
                        [
                            scalar_features(a, b, c, arm // 2, mask)
                            for a, b, c in zip(
                                f.numpy(),
                                self.parts.numpy(),
                                self.base.numpy(),
                                strict=True,
                            )
                        ]
                    )
                    actual = encode(f, self.parts, self.base, mask)
                    self.assertEqual(actual.dtype, torch.float32)
                    np.testing.assert_allclose(
                        actual.numpy(), expected, rtol=2e-7, atol=2e-7
                    )
                    reverse = encode(f, -self.parts, self.base, mask)
                    self.assertTrue(torch.equal(reverse[..., :-1], -actual[..., :-1]))
                    self.assertTrue(torch.equal(reverse[..., -1], actual[..., -1]))
        for bad in (-1, 6):
            with self.assertRaises(ValueError):
                fusion.encoder(bad)

    def test_ticket_broadcast_and_cross_channel_information(self):
        parts = self.parts.clone()
        parts[:, :, 0] += 0.125
        parts[:, :, 1] -= 0.125
        for index in (0, 2, 4):
            encode = fusion.encoder(index)
            x = encode(self.f[0], self.parts, self.base[0], True)
            same = encode(
                self.f[0].expand_as(self.f), self.parts, self.base[0].expand(4), True
            )
            self.assertTrue(torch.equal(x, same))
            recoded = encode(self.f[0], parts, self.base[0], True)
            self.assertEqual(torch.equal(x, recoded), index == 4)
            self.assertEqual(x[0, :6].count_nonzero().item(), 0)
            self.assertGreater(x[2, :6].abs().sum().item(), 0)


class WidthAndReplayTest(unittest.TestCase):
    def test_fit_and_cost_use_actual_input_width(self):
        # Interrupt at the first synthetic read, before any training step.
        class FirstBatch(Exception):
            pass

        def stop(_):
            raise FirstBatch

        v = {
            "part": np.array([[0.25, 0.5], [-0.25, -0.5]]),
            "reverse": np.array([1, 0]),
        }
        z = {
            "row": np.zeros((1, 4096), int),
            "target": np.tile([0.75, 0.75, 0.25, 0.25], (1, 1024)),
            "ids": np.tile([[0, 0], [0, 1], [1, 0], [1, 1]], (1, 1024, 1)),
        }
        dim = 11
        for arm, inputs in ((0, 15), (2, 8), (5, 8)):
            sizes = []

            def capture(parameters, *, sizes=sizes, **kwargs):
                sizes.append([tuple(p.shape) for p in parameters])

            with (
                torch.random.fork_rng(devices=[]),
                patch.object(torch.optim, "Adam", capture),
            ):
                with self.assertRaises(FirstBatch):
                    train.fit(
                        1,
                        stop,
                        torch.ones(1, 2, 6),
                        torch.zeros(1),
                        v,
                        z,
                        0,
                        dim,
                        True,
                        True,
                        encode=fusion.encoder(arm),
                    )
                width = (inputs * dim - 1) // (inputs + 2)
                self.assertEqual(
                    sizes,
                    [
                        [(inputs, dim)],
                        [(1, inputs), (1,)],
                        [(width, inputs), (width,), (1, width), (1,)],
                    ],
                )
                block = SimpleNamespace(mlp=nn.Linear(3, 7))
                net = SimpleNamespace(
                    model=SimpleNamespace(
                        language_model=SimpleNamespace(layers=[block])
                    )
                )
                heads = [
                    nn.Linear(inputs, 1),
                    nn.Sequential(
                        nn.Linear(inputs, width), nn.Tanh(), nn.Linear(width, 1)
                    ),
                ]
                costs = ordered.cost(net, dim, heads, inputs=inputs)
                self.assertEqual(costs["internalParams"], inputs * dim)
                self.assertEqual(
                    costs["internalMAC"], inputs * dim + 2 * (21 + 2 * dim)
                )
                self.assertEqual(costs["linearMAC"], inputs)
                self.assertEqual(costs["tanhMAC"], (inputs + 1) * width)
                self.assertEqual(costs["externalParams"], width * (inputs + 2) + 1)

    def test_replay_encodes_both_main_and_correction_paths(self):
        zero = torch.zeros(1, 1, 1)
        slot = SimpleNamespace(x=zero, raw=zero, read=lambda x: (x, x), norm=1)
        general = SimpleNamespace(
            measure=lambda *_: {"flipCount": [0, 0], "maxLogit": [0, 0]}
        )
        old = SimpleNamespace(
            old=SimpleNamespace(general=general),
            bounded=lambda x: x,
            live=lambda *_: 0,
            write=lambda _, delta: delta,
            balance=lambda y: y[:, 0],
        )
        fake = SimpleNamespace(correction=lambda *_: np.tile([[0, 2]], (4, 1)))
        v = {"part": np.array([[0.5, 0], [0, 0.5], [-0.5, 0]]), "pure": [0, 1]}
        ids = np.array([[0, 2], [2, 0], [0, 0]])
        pairs = torch.tensor(v["part"][ids]).expand(48, 3, 2, 2)
        matrix = torch.zeros(8, 1)
        matrix[6, 0] = 0.125
        heads = [lambda x: x[:, 6], lambda x: x[:, 7]]
        with patch.multiple(replay, old=old, replay=fake), patch("builtins.print"):
            values, _ = replay.evaluate(
                None,
                None,
                lambda _: slot,
                {"current": None, "family": None},
                torch.ones(48, 2, 6),
                torch.ones(48),
                v,
                slot,
                matrix,
                heads,
                pairs,
                encode=fusion.pooled,
            )
        np.testing.assert_array_equal(
            values["margin"], np.tile([0.0625, -0.0625, 0], (48, 1))
        )
        self.assertTrue((values["repair"] > 0).all())
        np.testing.assert_array_equal(values["external"][0], values["margin"] * 8)
        np.testing.assert_array_equal(values["external"][1], 1)


if __name__ == "__main__":
    unittest.main()
