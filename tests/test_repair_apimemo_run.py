import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace

import numpy as np
import rtm_repair_apimemo_run as m
import torch
from rtm_repair_apimemo_check import history_tokens, physical


class Chars:
    def __call__(self, s, add_special_tokens=False):
        return SimpleNamespace(
            input_ids=([1] if add_special_tokens else []) + list(map(ord, s))
        )

    def decode(self, ids):
        return "".join(map(chr, ids))


class Accum(torch.nn.Module):
    def forward(self, x):
        return x + x.cumsum(1) * 0.1


class Toy:
    def __init__(self):
        self.model = SimpleNamespace(
            language_model=SimpleNamespace(layers=[Accum() for _ in range(8)])
        )
        self.lm_head = SimpleNamespace(weight=torch.zeros((4, 2)))

    def __call__(self, input_ids, **kwargs):
        x = torch.stack([input_ids, input_ids % 17], -1).float()
        for block in self.model.language_model.layers:
            x = block(x)
        return SimpleNamespace(logits=x[:, -1:])


class Run(unittest.TestCase):
    def setUp(self):
        self.t = Chars()
        self.data = {
            "rows": np.array(list(np.ndindex(32, 2, 2))),
            "runs": np.array(
                [[["(1,)", "11", "21"], ["(2,)", "12", "22"], ["(3,)", "13", "23"]]]
                * 32
            ),
        }

    def test_record_source(self):
        records, values = m.encode_records(self.t, self.data["runs"][:, :2])
        self.assertEqual(len(records), 192)
        self.assertEqual(self.t.decode(records[1][1:]).split(), ["F(1,)", "=", "11"])
        self.assertTrue(all("(3,)" not in self.t.decode(row) for row in records))
        with self.assertRaises(ValueError):
            m.encode_records(self.t, self.data["runs"])
        prompts, loc = m.prompts(self.t, self.data["runs"], self.data["rows"], values)
        self.assertTrue(
            self.t.decode(prompts[1]).endswith("F(3,)\nA. 23\nB. 13\nAnswer (A or B):")
        )
        self.assertEqual(prompts[1][loc[1, 2]], 10)

    def test_toy(self):
        net = Toy()
        with redirect_stdout(io.StringIO()):
            r = m.capture(net, self.t, [0, 1], "cpu", self.data)
        r.update(
            ordinaryFirst=np.zeros(24, int),
            ordinaryLast=np.zeros(24, int),
            ordinaryError=np.zeros(24),
        )
        np.testing.assert_array_equal(physical(r), np.zeros(4))
        self.assertFalse(
            any(k._forward_pre_hooks for k in net.model.language_model.layers)
        )
        self.assertTrue((r["recordLengths"] > 18).all())
        self.assertFalse(np.array_equal(r["logits"][7], r["logits"][19]))

        history_tokens(r)
        for row, col in ((0, 1), (3, 2), (5, -2)):
            r["records"][row, col] += 1
            with self.assertRaises(ValueError):
                history_tokens(r)
            r["records"][row, col] -= 1
