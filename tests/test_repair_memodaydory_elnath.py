import unittest

import rtm_repair_memodaydory_elnath as e
import torch


class ElnathTests(unittest.TestCase):
    def test_locked_transient(self):
        s = torch.ones((2, 9), dtype=torch.bool)
        v, repeat, t = e.channels(s, torch.tensor([[True], [False]]), s, ~s[:, :2])
        self.assertFalse(v.any())
        self.assertEqual(repeat.tolist(), [[False, False], [True, True]])
        self.assertEqual(t.tolist(), [[False, False], [True, True]])

    def test_redraw_only_logger(self):
        s = torch.ones((2, 9), dtype=torch.bool)
        v, repeat, t = e.channels(s, torch.tensor([[True], [False]]), ~s, s[:, :2])
        self.assertTrue(v.all())
        self.assertEqual(repeat.tolist(), [[True, True], [False, False]])
        self.assertTrue(t.all())

    def test_sensor_thresholds(self):
        sign = torch.tensor([0, 0, 1, 1])
        noise = torch.tensor([0.73, 0.75, 0.97, 0.99], dtype=torch.float64)
        self.assertEqual(e.measure(sign, noise).tolist(), [True, False, True, False])

    def test_word_and_probe_index(self):
        counts, hits = e.collapse(
            torch.tensor([[1, 0, 1]]), torch.tensor([[0, 1]]), torch.tensor([[31, 23]])
        )
        self.assertEqual(sum(counts), 3)
        self.assertEqual([i for i, c in enumerate(counts) if c], [25, 26, 29])
        self.assertEqual([h[26] for h in hits], [31, 23])

    def test_common_auxiliary_counts(self):
        counts, hits = e.collapse(
            torch.zeros((2, 3)),
            torch.tensor([[0, 0], [0, 1]]),
            torch.tensor([[3, 2], [7, 1]]),
        )
        self.assertEqual(counts[:5], [2, 2, 0, 1, 1])
        self.assertEqual(hits[0][:5], [10, 10, 0, 3, 7])
        self.assertEqual(hits[1][:5], [3, 3, 0, 2, 1])
