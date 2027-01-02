"""Independent toy checks for Dory's final query and selective Q/K changes."""

import itertools
import math
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_compact import Compact
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_model import Dory
    from rtm_repair_memodaydory_slot_model import forward as slot
    from rtm_repair_memodaydory_switch_attention import forward


@unittest.skipIf(torch is None, "requires torch")
class SwitchAttention(unittest.TestCase):
    def setUp(self):
        cfg, params, *_ = fixture(torch.float32, 990711)
        self.net = Compact(cfg, params)
        self.native = Dory(cfg, params)
        self.rng = torch.Generator().manual_seed(990712)
        self.x = torch.randn((8, 3, 8), generator=self.rng)
        self.fixed = torch.randn((8, 3, 8), generator=self.rng)

    def close(self, a, b):
        torch.testing.assert_close(a, b, rtol=2e-6, atol=2e-6)

    def test_slot_and_native(self):
        first = self.x.clone()
        s12, s13 = slot(self.net, self.x[:, 2], self.x[:, :2], torch.zeros(8))
        h = self.native.layer(self.x, 12)
        for explicit in (False, True):
            y = forward(self.net, self.x, explicit=explicit)
            self.assertEqual(set(y), {"h12", "h13", "query", "key", "value", "weights"})
            self.close(y["h12"], s12)
            self.close(y["h13"], s13)
            self.close(y["h12"], h[:, 2])
            self.close(y["h13"], self.native.layer(h, 13)[:, 2])
            self.assertEqual(y["query"].shape, (8, 4, 2))
            self.assertEqual(y["key"].shape, (8, 4, 3, 2))
            self.assertEqual(y["value"].shape, (8, 4, 3, 2))
            self.assertEqual(y["weights"].shape, (8, 4, 3))
            self.close(y["weights"].sum(-1), torch.ones(8, 4))
            self.assertTrue((y["weights"] > 0).all())
            for name in ("key", "value"):
                self.assertTrue(torch.equal(y[name][:, ::2], y[name][:, 1::2]))
        self.assertTrue(torch.equal(self.x, first))

    def test_all_projection_controls(self):
        # Non-contiguous input, varying batch, and optional projection biases.
        for name, w in list(self.net.w.items()):
            if name.startswith(
                ("model.layers.12.mixer.", "model.layers.13.mixer.")
            ) and name.endswith(".weight"):
                self.net.w[name[:-6] + "bias"] = (
                    torch.randn(w.shape[0], generator=self.rng) * 0.05
                )
        x = self.x[::3]
        ref = self.fixed[::3]
        active = forward(self.net, x)
        frozen = forward(self.net, ref)
        for q, k in itertools.product((False, True), repeat=2):
            flags = {"fixed": ref, "freeze_q": q, "freeze_k": k}
            y = forward(self.net, x, **flags)
            with patch(
                "torch.nn.functional.scaled_dot_product_attention",
                side_effect=AssertionError,
            ):
                direct = forward(self.net, x, explicit=True, **flags)
            for tag in y:
                self.close(y[tag], direct[tag])
            self.assertTrue(torch.equal(y["query"], (frozen if q else active)["query"]))
            self.assertTrue(torch.equal(y["key"], (frozen if k else active)["key"]))
            self.assertTrue(torch.equal(y["value"], active["value"]))
            if q or k:
                self.assertFalse(torch.equal(y["weights"], active["weights"]))
            out = []
            for i in range(len(x)):
                heads = []
                for h in range(4):
                    probs = [
                        math.exp(
                            torch.dot(y["query"][i, h].double(), v.double()).item()
                            / math.sqrt(2)
                        )
                        for v in y["key"][i, h]
                    ]
                    p = torch.tensor(probs, dtype=torch.float64)
                    p = p / p.sum()
                    self.close(y["weights"][i, h], p.float())
                    heads.append((p @ y["value"][i, h].double()).float())
                out.append(torch.cat(heads))
            h12 = x[:, 2] + self.native.linear(
                "model.layers.12.mixer.o_proj", torch.stack(out)
            )
            self.close(y["h12"], h12)
            self.close(y["h13"], self.native.layer(h12[:, None], 13)[:, 0])

    def test_isolation_and_order(self):
        x = self.x.clone()
        x[0, :2].neg_()
        first = forward(self.net, self.x)
        second = forward(self.net, x)
        third = forward(self.net, self.x[:, [1, 0, 2]])
        for name in ("weights", "h12", "h13"):
            self.assertTrue(torch.equal(first[name][1:], second[name][1:]))
            self.assertFalse(torch.equal(first[name][0], second[name][0]))
        self.assertTrue(torch.equal(first["query"], second["query"]))
        self.close(first["weights"][:, :, [1, 0, 2]], third["weights"])
        self.close(first["h13"], third["h13"])
        self.close(first["h13"][:1], forward(self.net, self.x[:1])["h13"])

    def test_folding_avoids_full_output(self):
        w = torch.randn(8, dtype=torch.float64, generator=self.rng)
        down = "model.layers.13.mixer.down_proj"
        bias = torch.randn(8, generator=self.rng)
        for add_bias in (False, True):
            if add_bias:
                self.net.w[down + ".bias"] = bias
            flags = {"explicit": True, "fixed": self.fixed, "freeze_k": True}
            full = forward(self.net, self.x, **flags)
            with patch.object(self.net, "linear", wraps=self.net.linear) as linear:
                result = forward(self.net, self.x, w13=w, **flags)
            names = [call.args[0] for call in linear.call_args_list]
            self.assertNotIn(down, names)
            self.assertEqual(result.keys(), (set(full) - {"h13"}) | {"folded"})
            for key in full.keys() - {"h13"}:
                self.assertTrue(torch.equal(full[key], result[key]))
            self.close(result["folded"], full["h13"].double() @ w)
            h = full["h12"]
            u = self.net.norm(h) * self.net.w["model.layers.13.norm.weight"]
            z = self.net.linear("model.layers.13.mixer.up_proj", u)
            update = (
                z.relu().square().double() @ self.net.w[down + ".weight"].double().T
            )
            if add_bias:
                update += bias.double()
            torch.testing.assert_close(
                result["folded"], (h.double() + update) @ w, rtol=1e-12, atol=1e-12
            )

    def test_rejects_invalid_readout(self):
        w = torch.ones(8, dtype=torch.float64)
        with self.assertRaises(ValueError):
            forward(self.net, self.x, w13=w)
        for bad in (w[:7], w.float(), w[None], w * float("inf"), 1):
            with self.assertRaises(ValueError):
                forward(self.net, self.x, w13=bad, explicit=True)

    def test_rejects_inputs(self):
        bad = self.x.clone()
        bad[0, 0, 0] = float("nan")
        for x in (
            None,
            self.x[0],
            self.x[:, :1],
            self.x[:, :, :4],
            self.x[:0],
            self.x.double(),
            bad,
        ):
            with self.assertRaises(ValueError):
                forward(self.net, x)
        for opts in (
            {"fixed": bad},
            {"fixed": self.x[:1]},
            {"freeze_q": True},
            {"freeze_k": True},
            {"freeze_q": 1},
            {"explicit": "yes"},
        ):
            with self.assertRaises(ValueError):
                forward(self.net, self.x, **opts)
        with torch.autocast("cpu"), self.assertRaises(ValueError):
            forward(self.net, self.x)

    def test_rejects_invalid_layers(self):
        for cfg in (
            {"n_input_layers": 13},
            {"layer_types": ["mlp"] * 52},
            {"num_attention_heads": 3},
            {"num_key_value_heads": 0},
            {"head_dim": 1},
            {"hidden_act": "silu"},
        ):
            with patch.dict(self.net.c, cfg), self.assertRaises(ValueError):
                forward(self.net, self.x)
        with (
            patch.dict(
                self.net.w,
                {
                    "model.layers.12.mixer.q_proj.weight": torch.zeros(
                        8, 8, dtype=torch.float64
                    )
                },
            ),
            self.assertRaises(ValueError),
        ):
            forward(self.net, self.x)
        self.net.w["model.layers.13.mixer.up_proj.weight"][0, 0] = float("nan")
        with self.assertRaises(ValueError):
            forward(self.net, self.x)
