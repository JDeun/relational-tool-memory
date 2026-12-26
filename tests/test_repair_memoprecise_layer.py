import unittest

import rtm_repair_memoprecise_layer as l
import torch
from test_repair_memocalc_run import Toy


class Value(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(191)
        self.rec = {k: torch.randn(16, 12) for k in ("h", "skip", "aux")}
        self.rec["final"] = Toy().replay(**self.rec)
        self.x = torch.randn(16, 3, 57)

    def test_match(self):
        torch.manual_seed(784001)
        new = l.Reader(12, "internal")
        torch.manual_seed(784001)
        previous = l.Reader(12, "previous")
        a = new(Toy(), self.rec, self.x)
        b = previous(Toy(), self.rec, self.x)
        for u, v in zip(a, b, strict=True):
            torch.testing.assert_close(u, v, rtol=0, atol=0)

    def test_zero(self):
        new = l.Reader(12, "internal")
        self.x[:, :, :19] = 0
        with torch.no_grad():
            new.extra.weight.fill_(0.1)
            a = new(Toy(), self.rec, self.x)
            b = new(Toy(), self.rec, -self.x)
            torch.testing.assert_close(a[1], -b[1])
            self.assertTrue((a[1].abs().sum(1) > 0).all())
            torch.testing.assert_close(
                new(Toy(), self.rec, self.x, 0)[1], torch.zeros_like(a[1])
            )

    def test_width(self):
        for w in (12, 1024, 1536):

            def n(path, width=w):
                return sum(p.numel() for p in l.Reader(width, path).parameters())

            self.assertEqual(n("internal"), n("external"))
            self.assertEqual(n("internal") - n("previous"), 304)
            self.assertIn(n("internal") - n("wide"), range(172))
