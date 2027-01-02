import unittest

import numpy as np
import torch
from route_lab import make
from route_memory import Routes, select, tensors, trace
from route_replica import replica


class TestDepth(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(484301011)
        self.x = make(484301012, per=32).public()
        self.net = Routes().eval()

    def test_external(self):
        p, d, r, sizes = trace(self.net, self.x, "inside", "adaptive")
        q, a, b = replica(*self.x, self.net.dump())
        self.assertEqual(sizes, [128, 64, 64])
        np.testing.assert_array_equal(d, a)
        np.testing.assert_allclose(r, b, atol=1e-12, rtol=0)
        np.testing.assert_allclose(p, q, atol=1e-12, rtol=0)
        fresh = Routes.load(self.net.dump())
        np.testing.assert_array_equal(p, fresh.run(self.x)[0])

    def test_chosen_only(self):
        one = self.net.run(self.x, rule="one")[0]
        three = self.net.run(self.x, rule="three")[0]
        for rule in ("adaptive", "entropy", "two", "random"):
            p, d, _, size = trace(self.net, self.x, "inside", rule, np.arange(128))
            self.assertEqual(size, [128, 128] if rule == "two" else [128, 64, 64])
            if rule != "two":
                np.testing.assert_array_equal((d == 3).reshape(-1, 64).sum(1), [32, 32])
                np.testing.assert_allclose(
                    p, np.where(d[:, None] == 3, three, one), atol=1e-12, rtol=0
                )
        self.assertTrue(np.array_equal(select(torch.zeros(64)).numpy(), np.arange(32)))

    def test_learning_path(self):
        x = tensors(self.x)
        out = list(self.net.dense(x, "inside"))[-1][1]
        out.log_softmax(1)[:, 0].sum().backward()
        self.assertTrue(self.net.block.read.weight.grad.norm() > 1e-8)
        self.assertTrue(self.net.sharp.grad.abs() > 1e-9)
        for m in ("late", "reverse", "off"):
            self.assertGreater(
                np.max(np.abs(self.net.run(self.x, m)[0] - self.net.run(self.x)[0])),
                1e-6,
            )

    def test_pre_post(self):
        from route_memory import correct
        from route_policy import condition

        env = make(484301014, per=32)
        public = env.public()
        p = self.net.run(public)[0]
        action = np.arange(len(p)) % 4 - 1
        obs = env.probe(action)
        before = p.copy()
        q = correct(p, public[3], action, obs)
        np.testing.assert_array_equal(before, p)
        np.testing.assert_allclose(
            q, condition(p, public[3], action, obs), rtol=1e-12, atol=1e-14
        )
        np.testing.assert_array_equal(q[action < 0], p[action < 0])
        self.assertGreater(abs(q - p).max(), 0.001)
