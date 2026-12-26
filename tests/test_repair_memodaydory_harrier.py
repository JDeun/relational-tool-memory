import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rtm_repair_memodaydory_harrier as h
import torch


class HarrierTest(unittest.TestCase):
    def test_affine_composition(self):
        x = torch.tensor([[[[1.0], [2.0]]]], dtype=torch.double)
        m = torch.eye(2, dtype=torch.double).reshape(1, 1, 2, 2)
        b = torch.zeros_like(x)
        state = x
        decay = torch.tensor([[0.5]], dtype=torch.double).log()
        gates = torch.tensor([[0.25, 0.75]], dtype=torch.double)
        keys = torch.tensor([[[[1.0, 0.0]], [[0.5, 0.5]]]], dtype=torch.double)
        values = torch.tensor([[[[0.25]], [[0.75]]]], dtype=torch.double)
        for _ in range(2):
            m, b = h.update(m, b, decay, gates, keys, values)
            state = h.slate.advance(state, decay, gates, keys, values)
            self.assertTrue(torch.allclose(state, m @ x + b, atol=1e-14, rtol=0))
        solved, ranks = h.inverse(torch.linalg.svd(m), state - b, 0)
        self.assertTrue(torch.allclose(solved, x, atol=1e-13, rtol=0))
        self.assertEqual(int(ranks.item()), 2)

    def test_truncate_equality_and_zero(self):
        m = torch.diag(torch.tensor([1.0, 0.25, 0.0], dtype=torch.double))
        residual = torch.ones((3, 1), dtype=torch.double)
        svd = torch.linalg.svd(m)
        full, rank = h.inverse(svd, residual, 0)
        self.assertEqual(full.flatten().tolist(), [1.0, 4.0, 0.0])
        self.assertEqual(int(rank), 2)
        trimmed, rank = h.inverse(svd, residual, 0.25)
        self.assertEqual(trimmed.flatten().tolist(), [1.0, 0.0, 0.0])
        self.assertEqual(int(rank), 1)

    def test_selection_priority(self):
        rows = {
            "full": {"hits": 8, "both": 3},
            "40": {"hits": 8, "both": 4},
            "16": {"hits": 8, "both": 4},
            "8": {"hits": 7, "both": 3},
        }
        self.assertEqual(h.choose(rows), "16")
        rows["full"]["hits"] = 9
        self.assertEqual(h.choose(rows), "full")

    def test_suffix_only_windows(self):
        net = SimpleNamespace(
            w={
                "model.embed_tokens.weight": torch.arange(8, dtype=torch.double)[
                    :, None
                ]
            }
        )
        windows = []

        def project(net, x):
            return None, x, torch.zeros_like(x), torch.zeros_like(x)

        def parts(net, window):
            windows.append(window.flatten().tolist())
            val = window[:, :, :1].unsqueeze(1)
            return val, val, None

        with (
            patch.object(h.slate.cache, "_project", project),
            patch.object(h.slate.cache, "_parts", parts),
        ):
            frames = list(h.maps(net, torch.tensor([[3, 7, 1, 6, 2]]), (4, 5)))
        self.assertEqual(windows, [[3, 7, 1, 6], [7, 1, 6, 2]])
        self.assertEqual([int(m.item()) for _, m, _ in frames], [1, 1])
        self.assertEqual([int(b.item()) for _, _, b in frames], [0, 0])

    def test_labels_and_reference_differ(self):
        x = torch.tensor([[-1.0], [0.0]], dtype=torch.double)
        head = (torch.ones(1, dtype=torch.double), 0.0)
        ref = torch.tensor([[1.0], [-1.0]], dtype=torch.double)
        row = h.measure(x, torch.tensor([[3], [1]]), head, ref)
        self.assertEqual(row["both"], 1)
        self.assertEqual(row["agree"], 0)
        self.assertEqual(row["ties"], 1)
        self.assertEqual(row["max_abs"], 2)
        self.assertEqual(h.combine([row, row])["rank_hist"], [0, 2, 0, 2])
