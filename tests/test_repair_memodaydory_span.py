"""Analytic and synthetic cases for joint GDP retraction."""

import unittest

import rtm_repair_memodaydory_span as span
import torch
from rtm_repair_memodaydory_spancheck import replay, verify


class Span(unittest.TestCase):
    def test_partial_unordered_requests_match_replay_without_state_leak(self):
        for dt in (torch.float32, torch.float64):
            q, k, v, g, beta = span.sample(3102, dt, 6)
            x = (q[..., :4], k[..., :2, :, :4], v[:, :, :2, :, :3], g, beta[:, :, :2])
            saved = [a.clone() for a in x]
            requests = ((3, 4), (1, 6), (2, 2), (0, 0), (0, 6), (1, 4), (3, 6), (6, 6))
            y = span.sweep(x, requests)
            self.assertEqual(y.shape, (2, 8, 4, 3))
            verify(x, requests, y)
            self.assertEqual(int(y[:, 4].count_nonzero()), 0)
            for a, b in zip(saved, x, strict=True):
                self.assertTrue(torch.equal(a, b))

    def test_single_token_and_endpoints(self):
        x = span.sample(3143, torch.float64, 1)
        requests = span.windows(1)
        y = span.sweep(x, requests)
        self.assertEqual(requests, ((0, 0), (0, 1), (1, 1)))
        self.assertEqual(span.windows(1, bench=True), ((0, 1),))
        self.assertEqual(int(y[:, 1].count_nonzero()), 0)
        torch.testing.assert_close(y[:, 0], y[:, 2], rtol=0, atol=1e-15)

    def test_reset_before_interval_does_not_cancel_small_decays(self):
        q, k, v, g, beta = span.sample(946, torch.float32, 5)
        g[:, 0] = -1e30
        g[:, 1:] = -0.5
        x = q, k, v, g, beta
        windows = ((1, 5), (1, 2), (2, 3), (4, 4), (5, 5))
        y = span.sweep(x, windows)
        torch.testing.assert_close(y, replay(x, windows), atol=1e-6, rtol=0)
        self.assertGreater(float(y[:, 0].abs().max()), 1e-4)

    def test_separate_directions_are_additive(self):
        q = torch.ones(1, 2, 1, 2, dtype=torch.float64)
        k = torch.eye(2, dtype=q.dtype).reshape(1, 2, 1, 1, 2)
        v = q.new_tensor([1, 2]).reshape(1, 2, 1, 1, 1)
        x = q, k, v, q.new_full((1, 2, 1), -0.1), q.new_ones(1, 2, 1, 1)
        predicted = span._forecast(x, span.windows(2))
        torch.testing.assert_close(
            predicted["joint"], predicted["sum"], rtol=0, atol=1e-15
        )

    def test_same_direction_is_not_additive(self):
        q = torch.ones(1, 2, 1, 1, dtype=torch.float64)
        k = q.unsqueeze(2)
        v = k.clone()
        x = q, k, v, q.new_zeros(1, 2, 1), q.new_ones(1, 2, 1, 1)
        spans = span.windows(2)
        z = span._forecast(x, spans)
        self.assertGreater(float(z["sum"][0, spans.index((0, 2)), 0, 0]), 0.99)
        self.assertEqual(float(z["joint"][0, spans.index((0, 2)), 0, 0]), 0)

    def test_reject_broken_intervals(self):
        x = span.sample(303, torch.float32, 4)
        for w in (
            None,
            (),
            ((2, 5),),
            ((3, 2),),
            ((2, 3), (2, 3)),
            ((2, 3, 4),),
            ((False, 0),),
            ((0, 0.5),),
            ((-1, 2),),
        ):
            with self.assertRaises(ValueError):
                span.sweep(x, w)
        for t in (0, -1, True, 4.0):
            with self.assertRaises(ValueError):
                span.windows(t)
