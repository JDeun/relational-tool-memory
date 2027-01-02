import unittest

import numpy as np
import torch
from rtm_change_memory import Agent, Cells, start


class MemoryTests(unittest.TestCase):
    def setUp(self):
        start(205)
        self.net = Cells()
        self.models = [self.net, self.net]

    def test_messages(self):
        a = np.array([2, 2])
        y = np.array([1, 0])
        agents = {
            mode: Agent(self.models, 2, mode)
            for mode in ("joint", "mute", "last", "reverse", "external")
        }
        for k in agents.values():
            k.record(a, y)
        m = agents["mute"]
        self.assertTrue(torch.equal(m.h[0, :2], m.h[1, :2]))
        j = agents["joint"]
        self.assertTrue(torch.equal(m.h[:, 2], j.h[:, 2]))
        self.assertFalse(torch.equal(j.h[0, :2], j.h[1, :2]))
        self.assertTrue(torch.equal(agents["reverse"].h[1, :2], j.h[0, :2]))
        self.assertTrue(torch.equal(agents["last"].out, j.h))
        self.assertTrue(torch.equal(agents["last"].h, m.h))
        for _ in range(3):
            j.record(2 - a, 1 - y)
            agents["external"].record(2 - a, 1 - y)
        self.assertEqual(j.fingerprint(), agents["external"].fingerprint())

    def test_symmetry(self):
        p = Agent(self.models, 2, "joint")
        for a in (0, 1, 2, 1, 1):
            p.record(np.array([a, (a + 1) % 3]), np.array([1, 1]))
        np.testing.assert_allclose(p.mean()[0], np.roll(p.mean()[1], -1), atol=1e-6)

    def test_correct_without_mutation(self):
        p = Agent(self.models, 2, "joint")
        for a in (0, 2, 1):
            p.record(np.array([a, a]), np.array([1, 1]))
        f = p.fingerprint()
        q = p.correct(0, [1], [0])
        self.assertTrue(torch.equal(q.h[0], p.h[0]))
        self.assertNotEqual(f, q.fingerprint())
        self.assertEqual(f, p.fingerprint())
        self.assertEqual(f, q.correct(0, [1], [1]).fingerprint())
