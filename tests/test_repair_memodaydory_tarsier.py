import math
import unittest
from types import SimpleNamespace as Box
from unittest.mock import patch

import rtm_repair_memodaydory_tarsier as a
import torch


def frame(k, q):
    def cols(v, heads):
        return torch.tensor(v, dtype=torch.float64).expand(1, heads, 3)

    z = torch.zeros(1, 4, dtype=torch.float64)
    return Box(
        q=cols(q, 2),
        k=cols(k, 4).unsqueeze(1),
        d=z,
        b=torch.ones_like(z),
        cache=Box(state=torch.zeros((1, 4, 3, 2), dtype=torch.float64), tail=z),
        x=z,
        u=z,
        hidden=z,
    )


class TarsierTest(unittest.TestCase):
    def test_noncommuting_heads(self):
        f = frame([1, 0, 0], [0, 1, 0])
        g = frame([0.5, 0.5, 0], [1, 0, 0])
        dirs = a.directions(Box(frames=[f] * 5 + [g]))
        self.assertEqual(len(dirs), 2)
        self.assertEqual(tuple(dirs[1].shape), (1, 4, 3))
        self.assertAlmostEqual(float(dirs[0][0, 0, 1]), 1 / math.sqrt(3), places=5)
        self.assertAlmostEqual(float(dirs[1][0, 0, 1]), -0.25 / math.sqrt(3), places=5)
        self.assertEqual(float(dirs[1][0, 0, 0]), 0)

    def test_raw_read(self):
        f = frame([0, 1, 0], [1, 0, 0])
        f.cache.state[..., 0, :] = 1
        d = torch.ones_like(f.cache.state)
        direction = torch.full_like(f.cache.state[..., 0], 2)
        stack = Box(nets=[Box(linear=lambda key, x: x)])
        with patch.object(a.z.g, "post", side_effect=lambda *args: args[4]):
            raw = a.hidden(stack, f, d, direction)
        self.assertAlmostEqual(float(raw[0, 0, 0]), 6 + 1 / math.sqrt(3), places=5)
        with self.assertRaises(ValueError):
            a.hidden(stack, f, d, direction[:, :2])

    def test_start_changes_only_first(self):
        f = frame([1, 0, 0], [0, 1, 0])
        base = Box(ids=torch.arange(5)[None, :], frames=[f] * 5)
        calls = []

        def step(stack, prev, word, site, effect):
            calls.append((prev, int(word[0]), site, effect))
            result = frame([1, 0, 0], [0, 1, 0])
            result.cache.state.fill_(prev + 1)
            return prev + 1, result

        lemur = Box(initial=lambda stack, n: 0, step=step)
        with patch.dict("sys.modules", {"rtm_repair_memodaydory_lemur": lemur}):
            outputs, delta = a.start(None, base, 9)
        self.assertEqual(len(outputs), 4)
        self.assertEqual(calls, [(i, i, 2, 9 if i == 0 else None) for i in range(4)])
        self.assertTrue(bool((delta == 4).all()))

    def test_changed_tokens_invalid(self):
        old = Box(ids=torch.tensor([[1]]))
        new = Box(ids=torch.tensor([[2]]))
        with self.assertRaises(ValueError):
            a.audit(None, None, old, new, None)
