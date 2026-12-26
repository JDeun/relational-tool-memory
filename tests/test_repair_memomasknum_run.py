import unittest

import numpy as np
import rtm_repair_memomasknum_run as r
import torch
from test_repair_memocalc_run import Toy


class Frozen(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)
        self.raw = {}
        sizes = []
        for path in r.PATHS:
            net = r.layer.Reader(12, path)
            if hasattr(net, "extra"):
                torch.nn.init.normal_(net.extra.weight)
            sizes.append(sum(t.numel() for t in net.parameters()))
            for k, v in net.state_dict().items():
                self.raw[path + "_" + k.replace(".", "_")] = v.numpy()
        self.raw["params"] = np.array(sizes)

    def test_equal_information(self):
        models = r.load_readers(12, self.raw, "cpu")
        self.assertTrue(
            all(not p.requires_grad for m in models.values() for p in m.parameters())
        )
        t = Toy()
        rec = {k: torch.randn(64, 12) for k in ["h", "skip", "aux"]}
        rec["final"] = t.replay(**rec)
        rec["logits"] = t.project(rec["final"])
        a = torch.randn(64, 3, 57)
        b = a.clone()
        b[..., 19:33] += 10
        with torch.no_grad():
            y, step, times, _, bound = r.measure(t, rec, models, a, "cpu")
            z = r.measure(t, rec, models, b, "cpu")[0]
            self.assertLess(float(bound.max()), 0.025001)
            self.assertEqual(y.shape, (64, 14, 2))
            self.assertEqual(len(times), 14)
            for i in [0, 2, 3, 4, 5, 6, 7, 12]:
                torch.testing.assert_close(y[:, i], z[:, i], rtol=0, atol=0)
            for i in [1, 8, 9, 10, 11, 13]:
                self.assertFalse(torch.equal(y[:, i], z[:, i]))
            torch.testing.assert_close(
                y[:, 0], t.project(t.replay(rec["h"] + step, rec["skip"], rec["aux"]))
            )
            torch.testing.assert_close(y[:, 12], rec["logits"])
            torch.testing.assert_close(r.mask(a)[..., :19], a[..., :19])
            torch.testing.assert_close(r.mask(a)[..., 33:], a[..., 33:])

    def test_corruption(self):
        self.raw["internal_extra_weight"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            r.load_readers(12, self.raw, "cpu")

    def test_pairing(self):
        idx = r.sample()
        self.assertEqual(len(set(idx)), 120)
        self.assertTrue(((idx >= 0) & (idx < 1023) & (idx % 2 == 0)).all())
