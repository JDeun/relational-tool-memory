import unittest

import numpy as np
import rtm_repair_memolive_layer as m
import torch
from rtm_repair_memolearn_layer import Adapter, Memory, rms
from test_repair_memolearn_tail import Gemma4, Network, Qwen35


def episode():
    return m.Episode(("(5,)", "6"), ("(8,)", "9"), ("(10,)", "11", "-10"))


def weights():
    size = len(episode().encode()[1])
    mod = Adapter(size * 2, 5)
    return {k.replace(".", "_"): v.numpy() for k, v in mod.state_dict().items()}


class OnePass(unittest.TestCase):
    def test_inside(self):
        torch.manual_seed(75)
        e = episode()
        module = m.Live(weights(), "cpu")
        h = torch.randn(3, 5)
        y = module(h, [None, e, e.revise(None)])
        self.assertTrue(torch.equal(h[0], y[0]))
        for index, p in [(1, e), (2, e.revise(None))]:
            past, b, q = p.encode()
            mem = Memory(
                None if past is None else torch.tensor(past[None]).float(),
                torch.tensor(b[None]).float(),
            )
            t = h[index : index + 1]
            k = mem.read(torch.tensor(np.array(q)[None]).float())
            torch.testing.assert_close(
                y[index : index + 1], t + rms(t) * module.adapter(k, t)
            )

    def test_ordinary_and_failure(self):
        e = episode()
        for b in [Qwen35(), Gemma4(3)]:
            live = m.Live(weights(), "cpu")
            net = Network(b).eval()
            if isinstance(b, Gemma4):
                net.keep = 1
            x = torch.tensor([[1, 2], [1, 2]])
            y, _n = live.run(net, x, [None, None])
            a, w = live.run(net, x, [None, e])
            torch.testing.assert_close(y[0], a[0], atol=0, rtol=0)
            self.assertEqual(w[0], 0)
            self.assertGreater(w[1], 0)
            with self.assertRaises(ValueError):
                live.run(net, x, [None])
            self.assertFalse(b.mlp._forward_pre_hooks)
            with self.assertRaises((IndexError, RuntimeError)):
                live.run(net, x + 111, [None, e])
            self.assertFalse(b.mlp._forward_pre_hooks)

    def test_bad_weights(self):
        d = weights()
        d["write_weight"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            m.Live(d, "cpu")
