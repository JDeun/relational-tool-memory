import unittest

import numpy as np
import rtm_repair_memopersist_run as p
import torch
from test_repair_memocalc_run import Toy


class Restore(unittest.TestCase):
    @torch.no_grad()
    def test_transfer(self):
        r = p.r
        torch.manual_seed(88)
        torch.set_num_threads(1)
        toy = Toy()
        rec = {k: torch.randn(48, 12) for k in ("h", "skip", "aux")}
        rec["final"] = toy.replay(**rec)
        rec["logits"] = toy.project(rec["final"])
        key = torch.randn(48, 3, 19)
        tr, m = [r.tensor(x[:, :48], "cpu") for x in r.src.rotate()]
        models, weights = r.fit(toy, rec, key, tr, m, "cpu", steps=4)
        restored, raw = p.restore(weights, 12, "cpu")
        self.assertNotIn("loss", raw)
        self.assertTrue(
            all(
                not t.requires_grad
                for net in restored.values()
                for t in net.parameters()
            )
        )
        a = r.measure(toy, rec, models, key, "cpu")
        b = r.measure(toy, rec, restored, key, "cpu")
        for x, y in zip(a[:-1], b[:-1], strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        with self.assertRaises(KeyError):
            p.restore({}, 12, "cpu")
        with self.assertRaises(ValueError):
            p.restore(
                {**weights, "internal_raw": np.array(np.nan, dtype=np.float32)},
                12,
                "cpu",
            )
