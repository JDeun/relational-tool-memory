import unittest

import numpy as np
import rtm_repair_memoseparate_run as s
import torch
from test_repair_memocalc_run import Toy


class Paired(unittest.TestCase):
    def test_loss(self):
        logits = torch.tensor(
            [[3.0, 1.0], [2.0, 6.0], [0.0, 5.0], [3.0, 0.0]], requires_grad=True
        )
        w = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
        loss = s.loss("internal", logits, w)
        np.testing.assert_allclose(
            float(loss.detach()), np.logaddexp([0, 0], [-3, -4]).mean(), rtol=1e-6
        )
        self.assertGreater(s.loss("unpaired", logits, w), loss)
        loss.backward()
        torch.testing.assert_close(logits.grad[::2], logits.grad[1::2].flip(1))
        with self.assertRaises(ValueError):
            s.loss("internal", logits[1:], w[1:])

    @torch.no_grad()
    def test_fit_and_mask(self):
        torch.set_num_threads(1)
        torch.manual_seed(72)
        t = Toy()
        rec = {k: torch.randn(64, t.width) for k in ("h", "skip", "aux")}
        rec["final"] = t.replay(**rec)
        rec["logits"] = t.project(rec["final"])
        key = torch.randn(64, 3, 19)
        key[1::2] = -key[::2]
        tr, m = [s.r.tensor(x[:, :64], "cpu") for x in s.src.train.rotate()]
        nets, raw = s.fit(t, rec, key, tr, m, "cpu", steps=4)
        self.assertEqual(tuple(nets), s.PATHS)
        self.assertEqual(raw["loss"].shape, (7, 4))
        self.assertFalse(np.array_equal(raw["loss"][0], raw["loss"][4]))
        self.assertTrue((raw["params"][:5] == 12 * (57 + 2 * t.width)).all())
        y, _d, g, b, _ = s.r.measure(t, rec, nets, key, "cpu")
        self.assertEqual(y.shape, (3, 64, 8, 2))
        self.assertLessEqual(g.max(), 2.50001)
        self.assertLessEqual(b.max(), 0.025001)
        check = s.drops(t, rec, nets, key, "cpu")
        for i in range(3):
            k = key.clone()
            k[:, i] = 0
            f, *_ = s.r.measure(t, rec, nets, k, "cpu")
            np.testing.assert_allclose(
                check["dropLogits"][:, :, i], f[:, :, 0].numpy(), atol=1e-7
            )
        with self.assertRaises(ValueError):
            s.fit(t, rec, key, tr, m + torch.arange(64)[None, :, None], "cpu", steps=2)
