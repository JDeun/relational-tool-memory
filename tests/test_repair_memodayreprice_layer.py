"""All 27 counterfactual scores must equal on-demand evaluation."""

import unittest
from types import SimpleNamespace

import torch
from rtm_repair_memodayreprice_layer import build, copy_row, response
from rtm_repair_memodaywriter_core import coefficients
from test_repair_memodaytrustscale_audit import example


class Reuse(unittest.TestCase):
    @torch.inference_mode()
    def test_tables(self):
        data, train, head = example()
        weights = [
            [[torch.as_tensor(train[k][b, j]) for k in "ABCVU"] for j in range(3)]
            for b in range(3)
        ]
        block = SimpleNamespace(
            mlp=torch.nn.Tanh(), post_attention_layernorm=torch.nn.Identity()
        )
        x, z = [torch.from_numpy(data[k][:, 0]) for k in ("x", "z")]
        args = block, False, x, z, coefficients(head, "cpu")
        mask = torch.from_numpy(data["prob"][0, :, None] >= 0.5)
        levels = torch.arange(-4.0, 5.0) / 2
        for j in range(3):
            table = build(*args, weights, j, levels, mask)
            self.assertEqual(table.shape, (27, 16))
            for i in range(27):
                row = copy_row(table, i)
                self.assertNotEqual(row.data_ptr(), table[i].data_ptr())
                direct = response(*args, weights[i // 9], j, levels[i % 9], mask)
                torch.testing.assert_close(row, direct, atol=1e-5, rtol=0)
