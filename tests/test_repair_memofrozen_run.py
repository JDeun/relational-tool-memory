import unittest

import numpy as np
import rtm_repair_memofrozen_run as r
import torch


class FrozenTest(unittest.TestCase):
    def test_reload(self):
        d = {
            "oldPhi": np.zeros((2, 8)),
            "testPhi": np.zeros((2, 16)),
            "tiny_trainError": np.zeros(16),
        }
        models = [r.layer.Write(10, 16, 8) for _ in r.layer.MODES]
        d["tiny_parameters"] = np.array(
            [sum(p.numel() for p in m.parameters()) for m in models]
        )
        for m, n in zip(models, r.layer.MODES, strict=True):
            for k, v in m.state_dict().items():
                d["tiny_" + n + "_" + k.replace(".", "_")] = v.numpy()
        restored, _ = r.restore(d, "tiny", "cpu")
        h, x = torch.randn(8, 10), torch.randn(8, 2, 16)
        for a, b in zip(models, restored, strict=True):
            self.assertFalse(b.training or any(p.requires_grad for p in b.parameters()))
            self.assertTrue(torch.equal(a(h, x)[0], b(h, x)[0]))
        del d["tiny_external_metric_weight"]
        with self.assertRaises(KeyError):
            r.restore(d, "tiny", "cpu")

    def test_identical_features_on_restored_states(self):
        src = r.src
        if 7523 not in src.PINS or not src.DEST.is_file():
            self.skipTest("Requires the captured inputs")
        d = src.io.load(src.DEST, src.PINS[7521])
        for n, name in enumerate(src.MODELS, 7522):
            raw = src.io.load(src.file(n, name), src.PINS[n])
            models, _ = r.restore(d, name, "cpu")
            h = torch.from_numpy(raw["h"])
            for w in (0, 1):
                a, b, q, _ = r.tensors("cpu", *r.ordered(d["testPhi"], src.ROWS, w))
                dist = r.layer.measure(a, b, q[:, :1].expand_as(q))
                for m, mode in zip(models, r.layer.MODES, strict=True):
                    edit, z = m(h, dist, mode == "single")
                    self.assertEqual(torch.count_nonzero(z).item(), 0)
                    self.assertEqual(torch.count_nonzero(edit).item(), 0)
