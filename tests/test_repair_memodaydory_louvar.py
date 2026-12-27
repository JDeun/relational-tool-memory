import unittest

import numpy as np
import rtm_repair_memodaydory_louvar as z
import torch


class Test(unittest.TestCase):
    def test_context(self):
        x = np.array([[1, -1, -1, 1], [1, 1, 1, -1]])
        state = z.start(x)
        self.assertEqual(
            state.flatten(1).tolist(), [[0, -1, 1, 0, 0, 0], [2, 1, -1, 0, 0, 0]]
        )
        w = z.belief(np.arange(1, 9), state)
        ref = z.j.normalize(
            z.j.likelihood(x, z.j.CONTEXT) * np.tile(np.arange(1, 9), 2)
        )
        np.testing.assert_allclose(w, ref)

    def test_values(self):
        w = np.zeros((2, 16))
        w[0, 0] = 1
        w[1, [0, 8]] = 0.5
        self.assertEqual(z.command(w, z.j.ACTIONS).tolist(), [-1, 2])
        self.assertEqual(z.command(w, ()).tolist(), [-1, -1])

    def test_skip(self):
        base = torch.ones(2, 1, 3, 2, dtype=z.D)
        new = z.add(base, torch.tensor([-1, 5]), torch.tensor([0.0, -1.0], dtype=z.D))
        self.assertTrue(torch.equal(new[0], base[0]))
        self.assertEqual(new[1, 0, 2, 1].item(), 0)

    def test_expanded(self):
        env = z.schedule(9310001)[1]
        net = z.o.t.make(env["net"])
        p = np.ones(8) / 8
        t, world, rec, ids, clean, x, raw = z.sample(
            net, z.d.axes(env["axes"]), env, p, dict.fromkeys(z.METHODS, p), "test", 9
        )
        result, audit = z.commit(net, z.init(env), p, t, rec, clean, x, raw)
        self.assertEqual(audit["direct_errors"], 0)
        self.assertEqual(z.grade(result, world, rec, ids)["stop"]["all"]["calls"], 0)
