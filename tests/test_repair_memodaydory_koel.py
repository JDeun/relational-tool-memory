import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_koel as k
import torch


class Recovery(unittest.TestCase):
    def test_bad(self):
        with self.assertRaises(ValueError):
            k.repair(None, [], None, None, None, 1, -1)

    def test_same_prefix(self):
        z = k.t.make(358211)
        d = k.h.draw(358212, 1, 3, 28, 3)
        c = k.h.capture(z, d.words)
        cache, out = k.suffix(z, c.saved, torch.tensor([[5, 6]]).repeat(3, 1))
        self.assertEqual(out.shape, (3, 2, 8))
        self.assertGreater(k.g.cache_error(cache, c.saved), 0)

    def test_shortcut(self):
        # Flip the first score. The second is a reset, the third is never evaluated.
        stack = k.t.make(358213)
        d = k.h.draw(358214, 1, 3, 16, 3)
        c = k.h.capture(stack, d.words)
        out = torch.ones(3, 3, dtype=k.DT)
        with patch.object(k.h, "compute", return_value=torch.ones(3, dtype=k.DT)):
            got, visits = k.repair(stack, c.rows, d.words, None, out, 0, -1)
            self.assertEqual(visits.tolist(), [2] * 3)
            self.assertEqual(got[1].tolist(), [-1, 1, 1])

    def test_last(self):
        stack = k.t.make(358215)
        d = k.h.draw(358216, 1, 2, 16, 2)
        c = k.h.capture(stack, d.words)
        w = torch.ones(8, 2, dtype=k.DT)
        old = k.h.replay(stack, c.rows, d.words, w, "input")
        vals, calls = k.repair(stack, c.rows, d.words, w, old, 1, -1)
        torch.testing.assert_close(vals[:, -1], -old[:, -1])
        self.assertEqual(calls.tolist(), [1, 1])
