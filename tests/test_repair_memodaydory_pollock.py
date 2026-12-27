import json
import unittest
from types import SimpleNamespace

import rtm_repair_memodaydory_pollock as p
import torch


def operation(key, beta):
    return torch.tensor([key], dtype=p.D), torch.tensor([beta], dtype=p.D)


class PollockTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p.o.t.setup()

    def test_two_positive_definite_steps_can_flip_a_sign(self):
        a = operation([0.8, -0.6, 0.0], 0.99)
        b = operation([0.8, 0.6, 0.0], 0.99)
        self.assertGreater(1 - 0.99 * (0.8**2 + 0.6**2), 0)
        self.assertEqual(p.certify([a], 1)[0].item(), 1)
        self.assertEqual(p.certify([b], 1)[0].item(), 1)
        sign, ambiguous = p.certify([a, b], 1)
        self.assertEqual(sign.item(), -1)
        self.assertEqual(ambiguous, 0)
        self.assertEqual(p.exact_sign([a, b], 0), -1)

    def test_exact_zero_and_small_positive(self):
        sign, ambiguous = p.certify([operation([1.0, 0.0, 0.0], 1.0)], 1)
        self.assertEqual(sign.item(), 0)
        self.assertEqual(ambiguous, 1)
        positive = operation([1.0, 0.0, 0.0], 1.0 - 2.0**-53)
        self.assertEqual(p.certify([positive], 1)[0].item(), 1)

    def test_direct_transport_and_underflow(self):
        key = torch.zeros(1, 2, 2, 3, dtype=p.D)
        key[0, 0, 0] = torch.tensor([0.8, -0.6, 0.0], dtype=p.D)
        key[0, 1, 0] = torch.tensor([0.8, 0.6, 0.0], dtype=p.D)
        step = SimpleNamespace(
            key=key,
            decay=torch.tensor([[-1.0, -2.0]], dtype=p.D),
            beta=torch.full((1, 2, 2), 0.99, dtype=p.D),
        )
        matrix = torch.zeros(1, 2, 3, 2, dtype=p.D)
        matrix[0, 0, 0, 0] = 2.0
        start = p.Track(matrix, matrix[:, 0, :, 0].clone(), [], 0.0, 0)
        end = p.advance(start, step)
        self.assertLess(end.direct[0, 0], 0)
        self.assertEqual(end.max_error, 0.0)
        self.assertEqual(end.mismatch, 0)
        self.assertTrue(torch.equal(end.state[:, 1], matrix[:, 1]))
        step.decay[0, 0] = -1000.0
        attenuated = p.advance(start, step)
        self.assertEqual(attenuated.direct[0, 0].item(), 0.0)
        self.assertEqual(p.certify(attenuated.operations, 1)[0].item(), -1)

    def test_real_projection_with_handmade_tokens(self):
        stack = p.o.t.make(9302001)
        x = torch.arange(24, dtype=p.D).reshape(3, 8) / 10.0 - 1.0
        y = x.flip(1).contiguous()
        score = torch.tensor([2.0, -1.0, 0.1], dtype=p.D)
        target = torch.tensor([1, -1, 1])
        first, initial, _ = p.f.ticket(stack, p.f.prefix(stack, len(x)), x, x * 0)
        cache, taps, _ = p.f.ticket(stack, first, y, y * 0)
        for site in p.s.SITES:
            name = site + "_0"
            track = p.start(initial[name], score)
            tap = taps[name]
            advanced = p.advance(track, tap.step)
            out = p.evaluate(advanced, tap, score, target, target, target)
            self.assertEqual(out["counts"]["frozen_vs_initial"], 0)
            self.assertEqual(out["counts"]["direct_vs_geometry"], 0)
            self.assertEqual(out["counts"]["projected_vs_direct"], 0)
            self.assertEqual(out["counts"]["full_direct_unequal_steps"], 0)
            json.dumps(out, allow_nan=False)
        clean = p.f.plain(stack, p.f.prefix(stack, len(x)), x)
        p.f.check(cache, p.f.plain(stack, clean, y))


if __name__ == "__main__":
    unittest.main()
