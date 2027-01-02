import unittest

import rtm_repair_memodaydory_owl as b
import torch


class Serial(unittest.TestCase):
    def test_sign(self):
        words = torch.tensor([[0, 5, 13, 14, 15], [0, 4, 12, 14, 13]])
        self.assertEqual(b.start(words).tolist(), [1, -1])
        self.assertEqual(b.reports(words)[:, 1, :].tolist(), [[1, -1], [1, -1]])

    def test_both_wirings(self):
        x = torch.tensor([[0, 5, 14, 14], [0, 4, 14, 14]])
        y = torch.tensor([[1, 1], [-1, -1]])
        self.assertEqual(b.learn_theta(b.History(x, y)), 1)
        self.assertEqual(
            b.learn_theta(b.History(torch.tensor([[0, 5, 13, 13], [0, 4, 13, 13]]), y)),
            -1,
        )

    def test_skip_reset(self):
        words = torch.tensor([[0, 5, 12, 14], [0, 4, 15, 13]])
        stack = b.t.make(358011)
        data = b.build(stack, words)
        scores = b.evaluate(stack, data, words, 1, None, (None, None), "bit")
        self.assertEqual(scores.tolist(), [[-1, -1], [1, -1]])

    def test_one(self):
        d = b.draw(358012, -1, 4, 28, 2)
        stack = b.t.make(358013)
        batch = b.build(stack, d.words)
        x = b.join(batch.frames, b.prior_labels(d))
        self.assertEqual(
            x.sign.tolist(), b.start(d.words).tolist() + d.truth[:, 0].tolist()
        )
        w = torch.ones((4, 3, 2), dtype=b.DT) / 16
        for h in (0, 2):
            torch.testing.assert_close(
                b.hidden(stack, x, h, w),
                b.hidden(stack, x, h, w, True),
                atol=1e-10,
                rtol=0,
            )

    def test_losses(self):
        d = b.draw(358014, -1, 5, 24, 3)
        s = b.metrics({"write": d.truth, "other": -d.truth}, d)
        self.assertEqual(s["metrics"]["other"]["max_trajectory"], 3)
        self.assertEqual(s["metrics"]["other"]["fixed"], 15)
