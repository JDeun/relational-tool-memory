"""Small propagation checks outside the EUROPIUM study seeds."""

import unittest

import rtm_repair_memodaydory_europium as e
import torch


class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stack = e.t.make(509)
        cls.previous = tuple(e.t.expand(s, 2) for s in cls.stack.prev)

    def test_packed_order(self):
        sections = e.channels(self.stack.nets[0])
        self.assertEqual(sections["q"].stop, self.previous[0].tail.shape[-1])
        self.assertEqual(sections["q"].stop - sections["q"].start, 6)
        self.assertEqual(sections["k"].stop, sections["q"].start)
        self.assertEqual(sections["v"].stop, sections["k"].start)

    def test_expanded_view_is_not_mutated(self):
        source = self.previous[0]
        start = source.tail.clone()
        noise = torch.tensor([[0.5] * 6, [0.0] * 6], dtype=e.t.DT)
        prior = e.write(source, slice(-6, None), noise)
        self.assertTrue(torch.equal(source.tail, start))
        self.assertTrue(torch.equal(prior.tail[:, 1:], start[:, 1:]))
        self.assertTrue(torch.equal(prior.tail[1], start[1]))
        self.assertTrue(torch.equal(prior.tail[0, 0, -6:], start[0, 0, -6:] + 0.5))
        self.assertIs(prior.state, source.state)

    def test_wrong_width(self):
        with self.assertRaises(ValueError):
            e.write(self.previous[0], slice(-6, None), torch.zeros(2, 1, dtype=e.t.DT))

    def test_clean_sequence(self):
        seq = self.stack.ctx.prefix
        for token, (_, actual) in zip(
            (8, 9), e.rollout(self.stack, self.previous, (8, 9)), strict=True
        ):
            seq = torch.cat(
                (
                    seq,
                    self.stack.ctx.net.w["model.embed_tokens.weight"][token].view(
                        1, 1, -1
                    ),
                ),
                1,
            )
            z = seq
            for h in range(5):
                z = self.stack.ctx.net.layer(z, h)
            torch.testing.assert_close(
                actual, z[:, -1].expand(2, -1), atol=e.TOL, rtol=0
            )

    def test_last_query_is_consumed(self):
        modified = list(self.previous)
        modified[2] = e.write(
            modified[2], slice(-6, None), torch.full((2, 6), 0.1, dtype=e.t.DT)
        )
        clean = e.advance(self.stack, self.previous, 8)
        changed = e.advance(self.stack, modified, 8)
        delta = e.compare(clean, changed, 2)
        self.assertEqual(delta["stored"]["max_abs"], 0)
        self.assertEqual(delta["output"]["rows"], 2)

    def test_row_criterion(self):
        self.assertEqual(
            e.summarize(torch.tensor([0, e.TOL, 2 * e.TOL], dtype=e.t.DT))["rows"], 1
        )
