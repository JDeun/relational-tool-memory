import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_contrast_capture as cap
import rtm_repair_contrast_data as src
import torch


class Input(unittest.TestCase):
    def test_balanced_roles(self):
        x = src.question("hi\nold\nA. x\nB. y\nAnswer:", 0)
        self.assertTrue(x[0].endswith("first?\nAnswer:"))
        self.assertTrue(x[1].endswith("last?\nAnswer:"))
        for text in x:
            self.assertNotIn("old", text)
            self.assertIn("hi\nA. x\nB. y\n", text)
        with self.assertRaises(ValueError):
            src.question("hi\nA. x\nAnswer:", 0)

    def test_hidden_depth_and_output(self):
        class Add(torch.nn.Module):
            def forward(self, x):
                return x + 1

        class Mini(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = SimpleNamespace(
                    language_model=SimpleNamespace(
                        layers=[Add() for _ in range(8)],
                        norm=Add(),
                        config=SimpleNamespace(),
                    )
                )
                self.lm_head = torch.nn.Linear(5, 6, bias=False)

            def forward(self, input_ids, **kwargs):
                h = input_ids.float()
                for layer in self.model.language_model.layers:
                    h = layer(h)
                return SimpleNamespace(
                    logits=self.lm_head(self.model.language_model.norm(h))
                )

        x = torch.arange(30).reshape(2, 3, 5)
        net = Mini()
        h, y, e, at = cap.capture(net, x, [1, 3])
        self.assertEqual(at, (4, 6, 8))
        for i, d in enumerate(at):
            np.testing.assert_array_equal(h[:, i], x[:, -1].numpy() + d)
        self.assertLess(e.max(), 0.002)
        np.testing.assert_allclose(y, net(x).logits.detach().numpy()[:, -1, [1, 3]])
