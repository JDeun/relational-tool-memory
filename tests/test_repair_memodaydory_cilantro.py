"""Small deterministic recurrences for the CILANTRO probes."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rtm_repair_memodaydory_cilantro as c
import torch


class CilantroTest(unittest.TestCase):
    def test_state_and_read_after_one_write(self):
        words = torch.zeros(8, 8, dtype=c.a.DT)
        net = SimpleNamespace(w={"model.embed_tokens.weight": words})
        zero = torch.zeros(1, 4, 3, 2, dtype=c.a.DT)
        prefix = c.a.g.cache.Cache(words[:1], zero)
        stack = SimpleNamespace(
            ctx=SimpleNamespace(net=net), nets=(net,) * 3, prev=(prefix,) * 3
        )

        def project(net, prev, x, count):
            r = torch.zeros(1, 2, 3, dtype=c.a.DT)
            r[:, :, 0] = 1
            return prev._replace(state=prev.state + 1), None, r

        def emit(net, layer, x, u, r, state, count):
            return x + state[:, :, 0].flatten(1)

        change = torch.zeros(1, 24, dtype=c.a.DT)
        change[0, 0] = 5
        with (
            patch.multiple(c.a.g, project=project, emit=emit),
            patch.object(c.a.g.s, "unit", lambda r: r),
        ):
            state, raw, hidden = c.trace(stack, 2, (5, 7), change)
        self.assertTrue(torch.equal(state, change + 2))
        self.assertEqual(raw.shape, (1, 2, 8))
        self.assertAlmostEqual(raw[0, 0, 0].item(), 7 / 3**0.5)
        self.assertAlmostEqual(raw[0, 1, 0].item(), 8 / 3**0.5)
        self.assertEqual(hidden[0, :, 0].tolist(), [11, 14])
        self.assertEqual(zero.count_nonzero().item(), 0)

    def test_operator_keeps_the_alternative_separate(self):
        def probe(stack, site, tokens, change):
            self.assertEqual(change.shape, (25, 24))
            raw = change.reshape(25, 3, 8)
            if tokens == (5, 7):
                raw = raw[:, [0, 0]]
            return None, raw + 9, None

        with patch.object(c, "trace", probe):
            matrices = c.operator(None, 0)
        eye = torch.eye(24, dtype=c.a.DT)
        self.assertTrue(torch.equal(matrices["current"], eye[:8]))
        self.assertTrue(torch.equal(matrices["pair"], eye[:16]))
        self.assertTrue(torch.equal(matrices["three"], eye))
        self.assertTrue(torch.equal(matrices["fork"], torch.cat((eye[:16], eye[:8]))))
