import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rtm_repair_memodaydory_azalea as z
import torch


class TestAzalea(unittest.TestCase):
    def test_seed_guards(self):
        self.assertTrue(set(z.SEEDS).isdisjoint(z.d.SEEDS))
        self.assertEqual(
            tuple(s + 100 for s in z.SEEDS), tuple(range(1792401, 1792405))
        )
        with self.assertRaises(ValueError):
            z.prepare(0)

    def test_stub_trajectory(self):
        weights = torch.tensor([[1, 2], [3, 4]], dtype=z.DT)
        net = SimpleNamespace(w={"model.embed_tokens.weight": weights})
        stack = SimpleNamespace(ctx=SimpleNamespace(net=net))
        raw = (
            torch.tensor([[1, 0, 1, 0, 1, 0]]),
            torch.tensor([0]),
            torch.tensor([1]),
            torch.tensor([0.25], dtype=z.DT),
        )

        def step(stack, cache, x):
            q = torch.tensor([[[1.0, 2.0, -1.0]]], dtype=z.DT)
            return [(x, None, q, None)], x + 1, cache + 1

        with (
            patch.object(z, "BATCH", 1),
            patch.object(z.d.a.t, "make", return_value=stack),
            patch.object(z.d.a, "initial", return_value=0),
            patch.object(z.d, "inputs", return_value=raw) as draw,
            patch.object(z.d, "advance", step),
        ):
            obj, f, taps, last, caches = z.prepare(z.SEEDS[0])
            draw.assert_called_once_with(1792401, 1, 2)
            self.assertIs(obj, stack)
            self.assertEqual(caches, 7)
            self.assertEqual(f.tolist(), [[0.25, 0.5, -0.25]])
            self.assertEqual(taps[0][0].tolist(), [[2.5, 3.5]])
            self.assertEqual(last.tolist(), [[3.5, 4.5]])
