import unittest

import rtm_repair_memodaydory_cricket as c
import torch


class Feedback(unittest.TestCase):
    def test_one(self):
        a = torch.tensor([[16, 4, 13, 14], [16, 5, 14, 12]])
        self.assertEqual(c.follow(a, 1).tolist(), [[1, 1], [1, -1]])

    def test_learn(self):
        x = torch.tensor([[16, 4, 13, 14], [16, 5, 14, 14]])
        self.assertEqual(c.learn_rule(c.Examples(x, torch.ones(2, 2))), 1)

    def test_training(self):
        stack = c.t.make(359011)
        d = c.sample(359012, -1, 4, 16, 3)
        a = c.training_rows(stack, d)
        self.assertEqual(a.previous[:4].tolist(), c.prior(d.words).tolist())
        self.assertEqual(a.target[4:8].tolist(), d.truth[:, 1].tolist())
        model = c.train(stack, a, 359013, steps=2)
        hist = c.trace(stack, d.words, model)
        for j in range(3):
            s = hist[j]
            torch.testing.assert_close(
                s.saved[1].state[:, 0, :, 0], s.m[:, None] * model.u
            )
        direct = c.trace(stack, d.words, model, "compact")
        self.assertEqual(c.compare(hist, direct, model.u)["decisions"], 0)

    def test_teacher(self):
        stack = c.t.make(359014)
        d = c.sample(359015, 1, 4, 16, 4)
        z = c.training_rows(stack, d)
        u = torch.tensor([0.04, -0.02, 0.1], dtype=c.DT)
        _, h = c.m.native(stack.nets[1], 2, c.m.commit(z.old, z.previous, u), z.h1)
        state = c.begin(stack, d.words, u, "physical")
        for i, word in enumerate(d.words[:, 2:].T):
            nxt = c.m.step(
                stack, state, word, u, lambda _, j=i: d.truth[:, j], "physical"
            )
            torch.testing.assert_close(nxt.h3, h[i * 4 : (i + 1) * 4])
            state = nxt.saved

    def test_grade(self):
        data = c.sample(359016, 1, 3, 20, 2)
        q = c.grade({"write": data.truth, "x": -data.truth}, data)
        self.assertEqual(q["metrics"]["x"]["fixed"], 6)
