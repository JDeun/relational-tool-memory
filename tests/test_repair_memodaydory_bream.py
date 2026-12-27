import unittest

import rtm_repair_memodaydory_bream as b
import torch


class PaidWrite(unittest.TestCase):
    def test_project(self):
        d = torch.tensor([[1.0, 2.0, 3.0], [3.0, 1.0, -4.0]], dtype=b.DT)
        q = torch.tensor([[0.0, 2.0, 0.0], [0.0, 0.0, 0.0]], dtype=b.DT)
        self.assertEqual(b.orthogonal(d, q).tolist(), [[1, 0, 3], [3, 1, -4]])

    def test_transport(self):
        stack = b.t.make(359011)
        net = stack.nets[1]
        old = b.t.expand(stack.prev[1], 2)
        x = stack.ctx.net.w["model.embed_tokens.weight"][[4, 6]]
        d = torch.tensor([[1.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=b.DT)
        clean = b.advance(net, old, x)
        changed = b.advance(net, b.add_column(old, d), x)
        expected = b.add_column(clean.cache, b.transport(clean, d))
        torch.testing.assert_close(
            changed.cache.state, expected.state, rtol=0, atol=1e-12
        )
        torch.testing.assert_close(changed.cache.tail, clean.cache.tail, rtol=0, atol=0)

    def test_same_read_then_release(self):
        stack = b.t.make(359012)
        data = b.Reports(
            torch.tensor([16, 19]),
            torch.tensor([[5, 6, 7, 12, 8, 9, 10], [4, 6, 5, 13, 7, 8, 6]]),
            torch.tensor([1.0, -1.0], dtype=b.DT),
        )
        fit = b.Fit(
            torch.arange(27, dtype=b.DT).reshape(9, 3) / 100,
            torch.ones((2, 9), dtype=b.DT),
        )
        clean = b.replay(stack, data, None, "base")
        write = b.replay(stack, data, fit, "protected")
        folded = b.replay(stack, data, fit, "direct")
        for x, y in zip(write, folded, strict=True):
            torch.testing.assert_close(x, y, atol=1e-11, rtol=0)
        for key in ("h3", "h4", "tail4", "state4"):
            torch.testing.assert_close(
                getattr(clean, key)[:, :3],
                getattr(write, key)[:, :3],
                atol=1e-11,
                rtol=0,
            )
        self.assertGreater(
            float((write.state2[:, 0] - clean.state2[:, 0]).abs().max()), 1e-6
        )
        self.assertGreater(float((write.h3[:, 3] - clean.h3[:, 3]).abs().max()), 1e-10)
        current = b.prepare(stack, data)
        for mode in ("free", "base", "protected"):
            score = b.training_logit(stack.nets[1], data, current, fit, mode)
            literal = b.replay(stack, data, fit, mode)
            torch.testing.assert_close(
                score, b.logit(fit, literal.h3[:, 3], data), atol=1e-11, rtol=0
            )

    def test_sign_reversal(self):
        stack = b.t.make(359013)
        data, _ = b.examples(359014, 3, 20)
        w = torch.ones(9, 3, dtype=b.DT)
        head = torch.zeros(2, 9, dtype=b.DT)
        out = b.replay(stack, data, b.Fit(w, head), "reverse")
        swapped = b.replay(
            stack, data._replace(paid=-data.paid), b.Fit(w, head), "protected"
        )
        torch.testing.assert_close(out.h4, swapped.h4)

    def test_optimize_tiny(self):
        # Hand-sized training fixture only. Do not use registered seeds.
        stack = b.t.make(359015)
        data, y = b.examples(359016, 5, 16)
        held, z = b.examples(359017, 3, 20)
        from unittest.mock import patch

        with patch.object(b, "CHECKPOINTS", (1, 2)):
            for mode in ("base", "free", "protected"):
                fit, hist = b.learn(
                    stack.nets[1],
                    (data, y, b.prepare(stack, data)),
                    (held, z, b.prepare(stack, held)),
                    359018,
                    mode,
                )
                self.assertIn(hist["chosen"], (1, 2))
                self.assertTrue(bool(torch.isfinite(fit.head).all()))

    def test_summary(self):
        x = torch.tensor([1.0, -1.0, 1.0])
        y = torch.tensor([-1.0, -1.0, -1.0])
        values = b.score({"protected": x, "other": y}, torch.tensor([1.0, 1.0, -1.0]))
        self.assertEqual(values["other"], {"hits": 1, "fixed": 1, "lost": 1})
        rows = [
            {
                "changes": {"max": 0.1, "changed": 2},
                "logit_error": 0.01,
                "target": values,
                "ordinary": {},
            }
        ] * 2
        s = b.summarize(rows)
        self.assertEqual(s["target"]["other"]["leave_network"], 0)
        self.assertEqual(s["changes"], {"max": 0.1, "changed": 4})
