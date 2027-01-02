import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rtm_repair_memodaydory_jackdaw as j
import torch


class DistractorReadout(unittest.TestCase):
    def test_source_order_and_common_noise(self):
        mock = torch.arange(16 * 12).reshape(16, 12) % 13
        with patch.object(torch, "randint", return_value=mock) as rng:
            ids = j.tokens((16, 17), 7)
        self.assertEqual(rng.call_args.args, (13, (16, 12)))
        self.assertEqual(rng.call_args.kwargs["generator"].initial_seed(), 7)
        self.assertEqual(ids.shape, (32, 14))
        self.assertEqual(ids[:, 0].tolist(), [16] * 16 + [17] * 16)
        self.assertEqual(ids[:, 1].tolist(), [13, 14] * 16)
        self.assertTrue(torch.equal(ids[::2, 2:], mock))
        self.assertTrue(torch.equal(ids[1::2, 2:], mock))

    def test_delay_counts_only_distractors(self):
        ids = torch.tensor([[21, 13, *range(12)], [21, 14, *range(12)]])
        net = SimpleNamespace(
            w={"model.embed_tokens.weight": torch.arange(32)[:, None]}
        )
        stack = SimpleNamespace(ctx=SimpleNamespace(net=net), nets=[net], prev=[None])
        prev = SimpleNamespace(tail=torch.zeros((2, 3)), state=torch.zeros((2, 1)))

        def project(net, old, x, calls):
            return (
                SimpleNamespace(
                    tail=torch.cat((old.tail[:, 1:], x), 1), state=old.state + x
                ),
                None,
                None,
            )

        with (
            patch.object(j.g.k.t, "expand", return_value=prev),
            patch.object(j.g.k.g, "project", side_effect=project),
        ):
            out = dict(j.stream(stack, ids))
        self.assertEqual(tuple(out), j.LAGS)
        for lag in j.LAGS:
            self.assertEqual(
                out[lag]["tail"][0].tolist(), [list(range(lag - 3, lag))] * 2
            )
            self.assertEqual(
                out[lag]["state"][0, :, 0].tolist(),
                [21 + t + sum(range(lag)) for t in (13, 14)],
            )

    def test_distinct_training_regimes(self):
        x = torch.tensor([[[-1.0], [1.0]]], dtype=torch.double)
        zero = torch.zeros_like(x)
        plain = {"state": x, "tail": zero}
        inverted = {"state": -x, "tail": zero}
        heads, rows = j.fit_all(
            {"repeated": [(0, plain), (3, plain)], "random": [(3, inverted)]}
        )
        self.assertNotIn("0", rows)
        a = j.g.measure(x, heads["repeated", 3, "state"])
        b = j.g.measure(x, heads["random", 3, "state"])
        self.assertEqual(a["both"], 1)
        self.assertEqual(b["hits"], 0)
        self.assertEqual(rows["3"]["random"]["tail"]["train"]["identical"], 1)
