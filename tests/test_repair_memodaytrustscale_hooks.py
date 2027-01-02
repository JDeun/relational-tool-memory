"""Check both residual hook placements on a small CPU block."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaytrustscale_layer as layer
import torch
from rtm_repair_memodaytrustscale_audit import check
from test_repair_memodaytrustscale_audit import example


class Hook(unittest.TestCase):
    @torch.inference_mode()
    def test_observed_against_compact(self):
        raw, train, head = example()
        params = layer.coefficients(head, "cpu")
        banks = [
            [[torch.from_numpy(train[k][i, j]) for k in "ABCVU"] for j in range(3)]
            for i in range(3)
        ]
        row = torch.from_numpy(raw["x"])
        strength = torch.arange(-4.0, 5.0) / 2
        block = SimpleNamespace(
            mlp=torch.nn.Tanh(),
            pre_feedforward_layernorm=torch.nn.Identity(),
            post_feedforward_layernorm=torch.nn.Identity(),
            post_attention_layernorm=torch.nn.Identity(),
        )

        def through(b, x):
            norm = b.pre_feedforward_layernorm if gemma else b.post_attention_layernorm
            value = b.mlp(norm(x))
            return x, x + (b.post_feedforward_layernorm(value) if gemma else value)

        for gemma in (False, True):
            groups = []
            for ctx in range(16):
                p = torch.from_numpy(raw["prob"][ctx])
                main = (
                    row[:, ctx],
                    (torch.arange(2)[:, None], torch.arange(16)[None, :]),
                )
                with (
                    patch.object(layer, "classify", return_value=(p, None)),
                    patch.object(layer, "hints", return_value=None),
                ):
                    groups.append(
                        layer.collect(
                            block,
                            block,
                            through,
                            gemma,
                            None,
                            ctx,
                            main,
                            params,
                            banks,
                            (),
                            strength,
                        )
                    )
            saved = layer.merge(groups)
            self.assertLess(np.max(check(saved, train, head)), 1e-4)
            self.assertLess(saved["errors"].max(), 1e-5)
