import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memoselect_run as r
import torch
from test_repair_memocenter_layer import Curve, example


class ReadTest(unittest.TestCase):
    def test_law(self):
        law = r.posterior()
        np.testing.assert_allclose(law.sum(), 1)
        np.testing.assert_allclose(law, law[[0, 2, 1]].swapaxes(1, 2))
        np.testing.assert_allclose(law[0, 0, 1, 0], law[0, 0, 1, 1])
        self.assertGreater(law[1, 0, 1, 0], law[1, 0, 1, 1])

    @torch.no_grad()
    def test_train(self):
        _, net, _ = example()
        rows = np.asarray(list(np.ndindex(32, 2, 2)))
        dummy = np.zeros((32, 3, 3))
        phi = np.random.default_rng(7566).normal(0, 0.1, (32, 3, 2, 16))

        def collect(t, d, x):
            return example(128)[0], np.zeros(128)

        with (
            patch.object(r, "materialize", return_value=([[]] * 128, None, None)),
            patch.object(r, "collect", collect),
        ):
            trained, data, lines, mean = r.train(
                Curve(), None, "cpu", dummy, phi, rows, [net] * 4
            )
        self.assertEqual(len(lines), 384)
        self.assertEqual(len(trained), 4)
        np.testing.assert_allclose(data["trainMean"].sum(1), 1, atol=1e-6)
        torch.testing.assert_close(mean.sum(), torch.tensor(1.0))

    @torch.no_grad()
    def test_history(self):
        rec, net, _ = example(8)
        gate = r.layer.Select()
        torch.nn.init.normal_(gate.score[-1].weight, std=0.05)
        a, b, c, d = torch.randn(4, 8, 16) * 0.1
        q = torch.randn(8, 2, 16) * 0.1

        def call(a, b, c, d):
            return r.answers(
                Curve(), rec, [gate] * 4, [net] * 4, (a, b, q, c), d, torch.ones(3) / 3
            )

        z = call(a, b, c, d)
        v = z["logits"]
        self.assertEqual(v.shape, (7, 7, 8, 2))
        self.assertEqual(z["audited"].shape, (2, 7, 4, 8, 2))
        self.assertFalse(z["identical"].any())
        self.assertTrue(torch.equal(v[0], v[3]))
        self.assertTrue(torch.equal(v[0], call(c, d, a, b)["logits"][5]))
        self.assertTrue(torch.equal(v[2], call(c, b, a, d)["logits"][2]))
        self.assertTrue(torch.equal(v[6], call(a, d, c, b)["logits"][6]))
        torch.testing.assert_close(
            z["audited"][:, 0], call(b, a, d, c)["audited"][:, 0].flip(0)
        )
        torch.testing.assert_close(
            v[0, 0], r.layer.render(Curve(), rec, z["liveStep"], "feedback")
        )
