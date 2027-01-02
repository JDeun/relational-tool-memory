import unittest

import numpy as np
import rtm_repair_memodaydory_dewstonejay as x
import torch


class Gating(unittest.TestCase):
    def test_replay(self):
        seed = 270166001
        w = x.start(seed)
        self.assertEqual(sum(p.numel() for p in w), 432)
        rng = x.a.stream(seed, 99, 7)
        a, b = rng.normal(size=(2, 23, 7))
        e = x.predict(a, b, w, True)
        np.testing.assert_allclose(x.outside(a, b, w), e, rtol=1e-12, atol=1e-12)
        self.assertGreater(np.max(abs(e - x.predict(a, b, w, False))), 1e-3)
        p = torch.tensor(b[:2], dtype=x.DT, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda u: x.net(torch.tensor(a[:2]), u, w, True), (p,)
            )
        )

    def test_service(self):
        seed = 270166001
        p, data = x.teach(seed)
        self.assertEqual(len(data[2]), 384)
        init = x.start(seed)
        weights = [x.fit(data, init, t) for t in (True, False)]
        report = x.trial(seed, 3, "return", p, weights)
        self.assertEqual(report["scores"]["memory"], report["scores"]["direct"])
        self.assertEqual(report["diag"]["revision"], 3)
        self.assertIn("analytic", report["scores"])
