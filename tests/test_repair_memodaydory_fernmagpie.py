import unittest

import rtm_repair_memodaydory_fernmagpie as r
import torch


class Matrix(unittest.TestCase):
    def test_physical(self):
        v = r.trial(100199001)
        self.assertLess(v["gradient"], 1.0e-7)

    def test_replace(self):
        args, x = r.draw(100199002)
        base, n, _data = r.prefix(args)
        matrix, b = r.inject(base, n, x)
        for value in (x, x.flip(-1), -x):
            t = matrix + r.w.outer(n, value - x)
            _y, out, _, _ = r.tail(args, t, n, b, 0.0)
            torch.testing.assert_close(out, value, rtol=0, atol=1.0e-12)
        with self.assertRaises(ValueError):
            r.prefix(tuple(a[:, :7] for a in args))
