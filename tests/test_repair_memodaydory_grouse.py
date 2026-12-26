import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rtm_repair_memodaydory_grouse as g
import torch


class CurrentStateReadout(unittest.TestCase):
    def test_pair_order_and_joint(self):
        cache = SimpleNamespace(
            tail=torch.arange(8).reshape(4, 2, 1),
            state=torch.arange(4).reshape(4, 1, 1),
        )
        values = g.features(cache)
        self.assertEqual(values["tail"].shape, (2, 2, 2))
        self.assertEqual(values["joint"][1].tolist(), [[4, 5, 2], [6, 7, 3]])

    def test_unpenalized_intercept(self):
        x = torch.tensor([[[2.0], [4.0]]], dtype=g.k.DT)
        w, b = g.fit(x)
        self.assertAlmostEqual(float(w.item()), 2 / (2 + g.PENALTY))
        self.assertAlmostEqual(float(b), -3 * float(w.item()))
        self.assertEqual(g.measure(x, (w, b))["both"], 1)

    def test_collision_and_tie_rule(self):
        x = torch.tensor(
            [[[1.0, 2.0], [1.0, 2.0]], [[4.0, 5.0], [4.0, 5.0]]], dtype=g.k.DT
        )
        out = g.measure(x, g.fit(x))
        self.assertEqual(out["identical"], 2)
        self.assertEqual(out["ties"], 4)
        self.assertEqual(out["positive_hits"], 2)
        self.assertEqual(out["negative_hits"], 0)
        self.assertEqual(out["both"], 0)

    def test_distance_alone_does_not_imply_accuracy(self):
        x = torch.tensor([[[-1.0], [1.0]]], dtype=g.k.DT)
        head = g.fit(x)
        a, b = g.measure(x, head), g.measure(x.flip(1), head)
        self.assertEqual(a["min_distance"], b["min_distance"])
        self.assertLess(b["min_signed"], 0)
        result = g.combine([a, b])
        self.assertEqual(result["networks_perfect"], 1)
        self.assertEqual(result["hits"], 2)
        self.assertEqual(result["both"], 1)

    def test_toy_cache_forgets_signal_at_third_delay(self):
        net = SimpleNamespace(
            w={"model.embed_tokens.weight": torch.arange(32, dtype=g.k.DT)[:, None]}
        )
        stack = SimpleNamespace(ctx=SimpleNamespace(net=net), nets=[net], prev=[None])
        prev = SimpleNamespace(
            tail=torch.zeros((4, 3), dtype=g.k.DT),
            state=torch.zeros((4, 1), dtype=g.k.DT),
        )

        def project(net, cache, x, calls):
            return (
                SimpleNamespace(
                    tail=torch.cat((cache.tail[:, 1:], x), 1), state=cache.state + x
                ),
                None,
                None,
            )

        with (
            patch.object(g.k.t, "expand", return_value=prev),
            patch.object(g.k.g, "project", side_effect=project),
        ):
            values = dict(g.stream(stack, (16, 24)))
        self.assertEqual(tuple(values), g.LAGS)
        self.assertEqual(values[0]["tail"][0, 1].tolist(), [0.0, 16.0, 14.0])
        self.assertEqual(values[2]["tail"][1, 0].tolist(), [13.0, 5.0, 5.0])
        self.assertTrue(torch.equal(values[3]["tail"][:, 0], values[3]["tail"][:, 1]))
        self.assertEqual(float(values[12]["state"][1, 1, 0]), 24 + 14 + 12 * 5)
