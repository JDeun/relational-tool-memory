import unittest

import rtm_repair_memopick_layer as l
import torch
from test_repair_memocalc_run import Toy


class Writing(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(91)
        torch.set_num_threads(1)
        self.rec = {k: torch.randn(1024, 12) for k in ("h", "skip", "aux")}
        self.rec["final"] = Toy().replay(**self.rec)
        self.x = torch.randn(1024, 3, 19)

    def test_directions(self):
        x = self.x
        r = self.rec
        for mode in ("internal", "external", "static", "direct"):
            model = l.Reader(12, mode)
            val, step, w = model(Toy(), r, x)
            rev, neg, weights = model(Toy(), r, -x)
            torch.testing.assert_close(weights, w)
            torch.testing.assert_close(w.sum(1), torch.ones(1024))
            if step is None:
                torch.testing.assert_close(val, -rev)
            else:
                torch.testing.assert_close(step, -neg)
                ref = r["final"] if mode == "external" else r["h"]
                self.assertLessEqual(
                    float((step / l.legacy.rms(ref)).detach().abs().max()), 0.025001
                )
                z = model(Toy(), r, x * 0)[0]
                torch.testing.assert_close(z, r["final"][:, :2])

    def test_static(self):
        torch.manual_seed(17)
        a = l.Reader(12, "internal")
        torch.manual_seed(17)
        b = l.Reader(12, "static")
        torch.testing.assert_close(
            a(Toy(), self.rec, self.x, 2)[0], b(Toy(), self.rec, self.x)[0]
        )
        self.assertFalse(any(p.requires_grad for p in b.weights.parameters()))

    def test_training(self):
        target = torch.full((1024, 2), 0.125)
        with torch.no_grad():
            model, curve = l.fit(Toy(), self.rec, self.x, target, "internal")
            self.assertEqual(len(curve), 80)
            self.assertTrue(torch.isfinite(curve).all())
            self.assertFalse(model.training)
            with self.assertRaises(ValueError):
                l.fit(Toy(), self.rec, self.x, target * 0, "direct")
