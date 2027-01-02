import unittest

import numpy as np
import rtm_repair_memodaydory_meadowpetrel as r
import torch


class Changes(unittest.TestCase):
    def test_teacher(self):
        w = r.h.draw(np.random.default_rng(991384), 32, 8)
        p = r.o.a.params()
        xs = r.paired(w, p)
        v = r.teacher(xs, p)
        for u, x in zip(v, xs, strict=True):
            actual = r.b.prior(x, p, w.task)[0]
            np.testing.assert_allclose(
                u.numpy()[np.arange(w.task.size), w.task.ravel()],
                actual.ravel(),
                rtol=0,
                atol=1e-12,
            )

    def test_penalty(self):
        e = torch.tensor([1.0, -1.0])
        for key, val in zip(("change", "both", "post"), (5.5, 1.5, 1.0), strict=True):
            self.assertEqual(r.penalty(e, e * 0, key), val)

    def test_missing(self):
        w = r.h.draw(np.random.default_rng(991385), 32, 4)
        p = r.o.a.params()
        self.assertTrue(torch.equal(*r.teacher(r.paired(w, p), p).unbind()))
