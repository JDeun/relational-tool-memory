"""Synthetic stress checks for the mirrored paired write."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_mirror as mirror
from rtm_repair_memodaydory_mirror_check import verify

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_mirror_model import reflect


class ReflectionTests(unittest.TestCase):
    def test_reject_unsealed_record(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "mirror.json").write_text("{}")
            with self.assertRaises(ValueError):
                mirror.audit(p, "no-seal")

    @unittest.skipIf(torch is None, "requires torch")
    def test_wide_step(self):
        rng = np.random.default_rng(980401)
        data = rng.normal(size=(17, 3072))
        for dtype in (np.float32, np.float64):
            a = data.astype(dtype)
            x, p = a[:8], a[8]
            u = a[9:] / 64
            u[1::2] = -u[::2]
            v, rank = reflect(*map(torch.from_numpy, (x, u, p)))
            self.assertTrue(verify(x, u, p, v.numpy(), rank.numpy()))
            self.assertTrue((rank == 3).all())
            self.assertTrue(torch.equal(v[1::2], -v[::2]))
            zero = x.copy()
            zero[:] = 0
            with self.assertRaises(ValueError):
                verify(x, u, p, zero, rank.numpy())
