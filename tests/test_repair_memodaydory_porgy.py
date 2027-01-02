import json
import unittest
from types import SimpleNamespace

import rtm_repair_memodaydory_porgy as m
import torch


def step(n, decay=0.0, beta=0.99):
    return SimpleNamespace(
        key=torch.tensor([[0.8, -0.6, 0.0], [0.8, 0.6, 0.0]], dtype=m.D)
        .reshape(1, 2, 1, 3)
        .expand(n, -1, -1, -1),
        beta=torch.full((n, 2, 1), beta, dtype=m.D),
        decay=torch.full((n, 1), decay, dtype=m.D),
    )


class PorgyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        m.o.t.setup()

    def test_positive_scale_is_independent_for_each_column(self):
        x = torch.tensor([[[3e-200, 0.0], [4e-200, -5.0], [0.0, 0.0]]], dtype=m.D)
        y = m.unit(x, 1)
        torch.testing.assert_close(
            y, torch.tensor([[[0.6, 0.0], [0.8, -1.0], [0.0, 0.0]]], dtype=m.D)
        )
        self.assertTrue(torch.equal(m.unit(x * 0, 1), x * 0))

    def test_dot_recovers_a_sign_changed_by_two_contractions(self):
        scores = torch.tensor([2.0, -0.25], dtype=m.D)
        for dtype in (m.D, torch.bfloat16):
            for normalize in (False, True):
                state = m.advance(m.start(scores, dtype), step(2), normalize)
                a, b = state.stored.double().unbind(2)
                self.assertTrue(torch.equal(m.f.sign(a[:, 0]), -m.f.sign(scores)))
                self.assertTrue(torch.equal(m.f.sign(m.f.dot(a, b)), m.f.sign(scores)))
                self.assertEqual(state.max_error, 0.0)
                self.assertEqual(state.stored.dtype, dtype)

    def test_separate_arithmetic_and_storage_loss(self):
        start = m.start(torch.tensor([-2.0], dtype=m.D), torch.bfloat16)
        raw = m.advance(start, step(1, -120.0), False)
        self.assertTrue(raw.rounded_away.all())
        self.assertFalse(raw.vanished.any())
        scaled = m.advance(start, step(1, -120.0), True)
        self.assertFalse(scaled.rounded_away.any())
        self.assertFalse(scaled.vanished.any())
        lost = m.advance(start, step(1, -1000.0), True)
        self.assertFalse(lost.rounded_away.any())
        self.assertTrue(lost.vanished.all())

    def test_temporary_real_projection_and_model_epsilon(self):
        stack = m.o.t.make(9304001)
        x = torch.arange(24, dtype=m.D).reshape(3, 8) / 12.0 - 1.0
        cache, taps, _ = m.f.ticket(stack, m.f.prefix(stack, 3), x, x * 0)
        tap = taps["2_0"]
        score = torch.tensor([-1.0, 2.0, -0.25], dtype=m.D)
        state = m.advance(m.start(score, m.D), step(3), True)
        report = m.evaluate(state, tap, score, m.f.sign(score))
        self.assertEqual(report["counts"]["native_vs_initial"], 0)
        self.assertEqual(report["counts"]["first_vs_initial"], 3)
        self.assertEqual(report["counts"]["direct_sign_mismatch"], 0)
        self.assertEqual(report["state_bytes"], 48)
        json.dumps(report, allow_nan=False)
        a, b = state.stored.unbind(2)
        tiny = b * 1e-8
        q = m.o.g.s.unit(tiny)
        self.assertTrue((q.norm(dim=1) < 1e-4).all())
        raw = m.project(tap, q, a)
        unit = m.project(tap, m.unit(tiny, 1), a)
        self.assertTrue((raw.raw.abs() < unit.raw.abs()).all())
        self.assertTrue(torch.equal(m.f.sign(raw.raw), m.f.sign(unit.raw)))
        m.f.check(cache, m.f.plain(stack, m.f.prefix(stack, 3), x))


if __name__ == "__main__":
    unittest.main()
