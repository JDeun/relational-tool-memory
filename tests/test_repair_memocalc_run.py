import unittest

import numpy as np
import rtm_repair_memocalc_run as r
import torch


class Toy:
    width = 12

    def replay(self, h, skip, aux):
        return torch.tanh(h) + skip + aux

    def project(self, final):
        return final[:, :2]


class Runner(unittest.TestCase):
    def test_train(self):
        torch.manual_seed(92)
        torch.set_num_threads(1)
        toy = Toy()
        rec = {k: torch.randn(480, 12) for k in ("h", "skip", "aux")}
        rec["final"] = toy.replay(**rec)
        rec["logits"] = toy.project(rec["final"])
        key = torch.randn(480, 19) / 32
        t = (key[:, 0] < 0).long()
        with torch.no_grad():
            models = {path: r.fit(toy, rec, key, t, path)[0] for path in r.PATHS}
            logits, delta, _time = r.measure(toy, rec, models, key, "cpu")
            self.assertEqual(logits.shape, (480, 6, 2))
            self.assertEqual(delta.shape, (480, 12))
            self.assertTrue(torch.isfinite(logits).all())
            torch.testing.assert_close(logits[:, 3], rec["logits"])
            self.assertEqual(
                sum(p.numel() for p in models["internal"].parameters()),
                sum(p.numel() for p in models["external"].parameters()),
            )
            blank, _, _ = r.measure(toy, rec, models, torch.zeros_like(key), "cpu")
            for i in [0, 1, 4, 5]:
                torch.testing.assert_close(blank[:, i], rec["logits"])

    def test_scale(self):
        x = np.ones((2, 3, 4, 19))
        self.assertEqual(r.to_key(x, "cpu").shape, (24, 19))
        with self.assertRaises(ValueError):
            r.to_key(x[..., :18], "cpu")
        with self.assertRaises(ValueError):
            r.fit(Toy(), {}, torch.ones(479, 19), torch.ones(479), "internal")
