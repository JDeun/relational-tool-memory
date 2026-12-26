import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rtm_repair_memodaydory_kestrel as r
import torch


class OrientationAndOffset(unittest.TestCase):
    def test_counts_and_boundary_ties(self):
        scores = torch.tensor(
            [[-2.0, 0.0], [0.0, 2.0], [-3.0, -2.0], [2.0, -1.0], [0.0, 0.0]]
        )
        result = r.stats(scores)
        self.assertEqual(result["negative_hits"], 2)
        self.assertEqual(result["positive_hits"], 3)
        self.assertEqual(result["both"], 1)
        self.assertEqual(result["bad_center"], 2)
        self.assertEqual(result["center_low"], 1)
        self.assertEqual(result["center_high"], 1)
        self.assertEqual(result["bad_direction"], 2)
        self.assertEqual(result["rounded_rule_diff"], 0)
        self.assertEqual(r.combine([result, result])["ties"], 8)

    def test_training_offset_not_recentered_at_test(self):
        x = torch.tensor([[[1.0], [3.0]], [[11.0], [13.0]]], dtype=r.k.DT)
        paired = r.fit(x, "paired")
        self.assertAlmostEqual(float(paired.slope.item()), 4 / (4 + r.g.PENALTY))
        self.assertAlmostEqual(float(paired.bias), -7 * float(paired.slope.item()))
        self.assertGreater(
            float(paired.slope.item()), float(r.fit(x, "linear").slope.item())
        )
        result = r.stats(r.predict(x.flatten(0, 1), paired).reshape(2, 2))
        self.assertEqual(result["bad_center"], 2)
        self.assertEqual(result["bad_direction"], 0)
        with self.assertRaises(ValueError):
            r.score_row(x[0], paired)

    def test_quadratic_combinations_and_batched_rows(self):
        z = torch.tensor([2.0, 3.0, 5.0], dtype=r.k.DT)
        self.assertEqual(
            r.expand(z, "quadratic").tolist(), [2, 3, 5, 4, 9, 25, 6, 10, 15]
        )
        x = torch.stack((-z, z, 2 * z, 3 * z))
        for method in r.METHODS:
            head = r.fit(x.reshape(2, 2, 3), method)
            expected = torch.stack([r.score_row(row, head) for row in x])
            torch.testing.assert_close(r.predict(x, head), expected)

    def test_paired_lookup_and_seed(self):
        toy = torch.tensor([[1, 0], [0, 1], [1, 1], [0, 0]])
        with patch.object(torch, "randint", return_value=toy) as draw:
            ids = r.tokens((17, 18), 25, 2, 2, (1, 11))
        self.assertEqual(draw.call_args.args, (2, (4, 2)))
        self.assertEqual(draw.call_args.kwargs["generator"].initial_seed(), 25)
        self.assertEqual(ids[0].tolist(), [17, 13, 11, 1])
        self.assertEqual(ids[1].tolist(), [17, 14, 11, 1])
        self.assertEqual(ids[4].tolist(), [18, 13, 11, 11])

    def test_single_row_stream(self):
        net = SimpleNamespace(
            w={"model.embed_tokens.weight": torch.arange(32)[:, None]}
        )
        stack = SimpleNamespace(nets=[net], ctx=SimpleNamespace(net=net), prev=[None])

        def project(net, cache, x, calls):
            return cache + x, None, None

        ids = torch.tensor([[17, 13, 11, 8, 1]])
        with (
            patch.object(r.k.t, "expand", return_value=torch.zeros((1, 1))),
            patch.object(r.k.g, "project", side_effect=project),
        ):
            values = dict(r.stream(stack, ids, (0, 2, 3)))
        self.assertEqual([float(z.item()) for z in values.values()], [30, 49, 50])
