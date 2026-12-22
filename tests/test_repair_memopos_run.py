import unittest

import numpy as np
import rtm_repair_memopos_run as r
import torch
from test_repair_memobind_run import FakeTail


class TailTest(unittest.TestCase):
    def test_padding(self):
        seq = (torch.randn(4, 6), torch.randn(4, 6), torch.randn(4, 2, 6))
        before = r.layer.distances(*seq)
        after = r.layer.distances(*r.padded(seq, 12))
        for a, b in zip(before, after, strict=True):
            torch.testing.assert_close(a, b[:, :6])
            self.assertTrue((b[:, 6:] == 0).all())
        with self.assertRaises(ValueError):
            r.padded(seq, 5)

    def test_inputs(self):
        d = {"q_auxLen": np.ones(512, int), "q_auxIds": np.full((512, 2), 2)}
        r.check_inputs(d, "q", [[2]] * 512)
        with self.assertRaises(ValueError):
            r.check_inputs(d, "q", [[2]] * 511 + [[3]])

    def test_neutral_and_revision(self):
        torch.set_num_threads(1)
        h = torch.randn(6, 8)
        rec = {
            "h": h,
            "skip": h,
            "aux": h,
            "final": h * 2 + 0.002,
            "logits": h[:, :2] * 2 + 0.00001,
        }
        models = [r.layer.Bounded(8, 12) for _ in range(3)]
        x, y, w, b = torch.randn(4, 6, 12) * 0.1
        q = torch.randn(6, 2, 12) * 0.1
        q[0, 0] = q[0, 1]
        new = (x, y, q, w)
        out = r.answers(FakeTail(), rec, models, tuple(a[..., :8] for a in new), new, b)
        self.assertEqual(out.shape, (13, 6, 2))
        self.assertFalse(torch.equal(out[0], rec["logits"]))
        self.assertTrue(torch.equal(out[0, 0], out[1, 0]))
        self.assertTrue(torch.equal(out[0, 0], out[3, 0]))
        self.assertTrue(torch.equal(out[1], out[7]))
        self.assertFalse(torch.equal(out[1], out[5]))

    def test_constant(self):
        v = torch.randn(4, 2, 12)
        v[..., :8] = torch.nn.functional.normalize(v[..., :8], dim=-1) * (0.75**0.5)
        a = r.constant_location((v,), 8)[0]
        torch.testing.assert_close(a.norm(dim=-1), torch.ones(4, 2))
        torch.testing.assert_close(a[..., :8], v[..., :8])
        self.assertTrue((a[:, 0, 8:] == a[:, 1, 8:]).all())

    def test_roundoff(self):
        from unittest.mock import patch

        q = torch.zeros(2, 2, 6)
        q[1, 0, 2] = 1e-8
        tiny = torch.full((2, 6), 1e-10)
        with patch.object(r.layer, "distances", return_value=(tiny, -tiny)):
            local, common = r.read_distances(None, q[:, 0], q)
            for x, y in ((local, tiny), (common, -tiny)):
                self.assertTrue((x[0] == 0).all())
                self.assertTrue(torch.equal(x[1], y[1]))
