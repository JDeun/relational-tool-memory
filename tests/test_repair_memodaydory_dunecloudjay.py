import unittest

import numpy as np
import rtm_repair_memodaydory_dunecloudjay as x
import torch


class Mixture(unittest.TestCase):
    def test_equivalence(self):
        seed = 270966001
        rng = x.a.stream(seed, 99, 1)
        post = rng.dirichlet(np.ones(20)).reshape(10, 2)
        known = (np.ones(5), np.arange(4), np.arange(4))
        raw = known[0].copy()
        raw[4] = 0
        self.assertTrue(np.all(x.atoms((raw, *known[1:]))[0][:, 6] == 1))
        X, P = x.atoms(known)
        f, r = x.features(known, post)
        np.testing.assert_allclose(post.ravel() @ X, f, atol=1e-14)
        np.testing.assert_allclose(post.ravel() @ P, r, atol=1e-14)
        w = x.b.narrow(x.u.start(seed))
        unique, rel, ids, mass, _ = x.pack([(known, post, 0)])
        out = (
            mass[:, :, None] * torch.softmax(x.b.shared(unique, rel, w, True), -1)[ids]
        ).sum(1)
        ref = x.mix(post, x.components(known, w, True), known[2])
        np.testing.assert_allclose(ref, out.numpy()[0], atol=1e-13)

    def test_real(self):
        seed = 270966001
        params, _, mean, raw = x.teach(seed)
        weights = x.train(raw, mean, x.b.narrow(x.u.start(seed)))
        report = x.trial(seed, 5, "return", params, weights)
        self.assertEqual(report["scores"]["memory"], report["scores"]["direct"])
        self.assertIn("product", report["scores"])
