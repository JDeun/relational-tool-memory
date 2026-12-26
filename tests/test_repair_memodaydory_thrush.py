import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rtm_repair_memodaydory_thrush as t
import torch


class ThrushTest(unittest.TestCase):
    def test_single_inverse_nonunit_key(self):
        state = torch.tensor([[[[3.0]]]], dtype=torch.double)
        decay = torch.zeros((1, 1), dtype=torch.double)
        beta = torch.full((1, 1), 0.5, dtype=torch.double)
        key = torch.full_like(state, 0.5)
        value = torch.full_like(state, 2.0)
        previous, denom, factor = t.undo(state, decay, beta, key, value)
        self.assertEqual(float(denom.item()), 7 / 8)
        self.assertAlmostEqual(float(previous.item()), 20 / 7)
        self.assertEqual(float(factor.item()), 1)

    def test_noncommuting_innovations_and_decay(self):
        x = torch.tensor([[[[2.0, -3.0], [1.0, 4.0]]]], dtype=torch.double)
        decay = torch.tensor([[0.625]], dtype=torch.double).log()
        beta = torch.tensor([[0.375, 0.625]], dtype=torch.double)
        keys = torch.tensor([[[[1.0, 0.0]], [[0.5, 0.5]]]], dtype=torch.double)
        values = torch.tensor([[[[2.0, -2.0]], [[1.0, 3.0]]]], dtype=torch.double)
        final = t.k.g.s.advance(x, decay, beta, keys, values)
        recovered, _, _ = t.undo(final, decay, beta, keys, values)
        self.assertTrue(torch.allclose(recovered, x, rtol=0, atol=1e-14))

    def test_suffix_windows_regenerated_without_signal(self):
        table = torch.arange(10, dtype=torch.double)[:, None]
        net = SimpleNamespace(w={"model.embed_tokens.weight": table})
        windows = []

        def project(net, x):
            return None, x, torch.zeros_like(x), torch.zeros_like(x)

        def parts(net, window):
            windows.append(window.flatten().tolist())
            val = window[:, :, :1].unsqueeze(1)
            return val, val, None

        cache = t.k.g.cache
        state = torch.ones((1, 1, 1, 1), dtype=torch.double)
        suffix = torch.tensor([[6, 1, 8, 0, 3, 9]])
        with (
            patch.object(cache, "_project", project),
            patch.object(cache, "_parts", parts),
        ):
            got, info = t.reverse(net, state, suffix)
        self.assertTrue(torch.equal(state, got))
        self.assertEqual(windows, [[8, 0, 3, 9], [1, 8, 0, 3], [6, 1, 8, 0]])
        self.assertEqual(info["nonfinite_any_step"], 0)

    def test_identical_input_and_nonfinite_estimate(self):
        ref = torch.tensor([[-1.0], [1.0]], dtype=torch.double)
        observed = torch.zeros_like(ref)
        estimate = torch.tensor([[float("nan")], [1.0]], dtype=torch.double)
        data = t.measure(
            ref, observed, estimate, (torch.ones(1, dtype=torch.double), 0.0)
        )
        self.assertEqual(data["nonfinite_rows"], 1)
        self.assertEqual(data["identical"], 1)
        self.assertEqual(data["agree"], 1)
        self.assertEqual(data["both"], 0)
        self.assertEqual(data["hits"], 1)

    def test_agreement_is_not_truth(self):
        ref = torch.tensor([[1.0], [-1.0]], dtype=torch.double)
        data = t.measure(ref, ref, ref, (torch.ones(1, dtype=torch.double), 0.0))
        self.assertEqual(data["agree"], 2)
        self.assertEqual(data["hits"], 0)
        self.assertEqual(data["max_abs"], 0.0)
