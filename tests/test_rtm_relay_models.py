import unittest

import numpy as np
import torch
from rtm_relay_bayes import plan
from rtm_relay_fit import fit
from rtm_relay_models import Direct, Recurrent, encode, pair_prediction, reread
from rtm_relay_protocol import Evidence


def demo():
    rng = np.random.default_rng(44)
    return Evidence(
        rng.integers(4, size=(9, 2)),
        rng.integers(4, size=(9, 6, 3)),
        rng.integers(2, size=(9, 2, 3)),
    )


class Network(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(58)
        torch.set_num_threads(1)

    def test_before(self):
        for net in (Recurrent(), Direct()):
            w, p, _ = net(*encode(demo()))
            x, y = [v.detach().double().numpy() for v in (w, p)]
            before, _ = plan(x / x.sum(-1, keepdims=True), y / y.sum(-1, keepdims=True))
            np.testing.assert_allclose(
                before, pair_prediction(w, p).detach().numpy(), atol=1e-6
            )
            self.assertEqual(p.shape, (9, 9, 6, 4))

    def test_symmetry(self):
        e = demo()
        swap = Evidence(e.tags, e.reports[:, :, [2, 1, 0]], e.audit[:, :, [2, 1, 0]])
        for net in (Recurrent(), Direct()):

            def evaluate(value, model=net):
                return pair_prediction(*model(*encode(value))[:2])

            torch.testing.assert_close(
                evaluate(e), evaluate(swap), atol=1e-6, rtol=1e-5
            )

    def test_path(self):
        net = Recurrent()
        x = encode(demo())
        p = net(*x)[1]
        for other in ("uniform", "rewire", "erase"):
            q = net(*x, mode=other)[1]
            self.assertGreater((p - q).abs().max().item(), 1e-6)

    def test_read_equivalence(self):
        p = torch.ones(3, 9, 6, 4) / 4
        sims = torch.randn(3, 6, 3)
        self.assertTrue((reread(sims, p, "recurrent") == 0).all())

    def test_train(self):
        e = demo()
        _, saved = fit(1, e, np.zeros((9, 2), int), steps=2)
        self.assertEqual(saved["flat"]["parameters"], saved["recurrent"]["parameters"])
        self.assertTrue(all(v["steps"] == 2 for v in saved.values()))
