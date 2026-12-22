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
