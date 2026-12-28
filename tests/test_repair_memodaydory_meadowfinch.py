import unittest

import numpy as np
import rtm_repair_memodaydory_meadowfinch as m
import torch


class Loss(unittest.TestCase):
    def test_shape(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(241)
        data, scale = m.trainset(rng, count=3)
        net = m.b.init(334)[0]
        cache = m.context(net)
        dim = data[1].shape[1]
        init = [
            torch.zeros(s, dtype=cache[0].dtype)
            for s in ((dim, 8), (8, 10), (dim, 10), (10,))
        ]
        models = {
            k: m.learn(net, cache, data, [torch.arange(4)], k, init) for k in m.MODES
        }
        out = m.group(rng, (net, cache, models), scale, 1, 48, 1)
        for k in m.MODES:
            for j in range(2):
                self.assertAlmostEqual(out[k][j][3], out["joint"][j][0])

    def test_targets(self):
        t, _, n = m.synth(np.random.default_rng(443))
        _, loss = m.features(t, n)
        np.testing.assert_allclose(
            loss,
            1 - m.f.effects(m.f.decisions(t), t)[:, :, :, 0].transpose(1, 0, 2),
            atol=1e-12,
        )
