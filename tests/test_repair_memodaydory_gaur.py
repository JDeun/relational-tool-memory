import unittest

import rtm_repair_memodaydory_gaur as a
import torch


class ReadCorrections(unittest.TestCase):
    def test_flip_one_confirmation(self):
        query = torch.tensor([6, 5, 7, 4])
        original = a.correction(query, False)
        changed = a.correction(query, True)
        self.assertEqual(
            (6 * original[:, 0]).tolist(), [[-2, 2], [0, -2], [2, 2], [2, 0]]
        )
        self.assertEqual(
            (6 * changed[:, 0]).tolist(), [[0, 0], [2, 0], [2, 2], [0, -2]]
        )
        self.assertEqual(changed[:, 1:].count_nonzero().item(), 0)
        self.assertEqual(original[:, 1:].count_nonzero().item(), 0)

    def test_temporary_matrix_does_not_persist(self):
        effect = a.correction(torch.tensor([4]), True)
        state = torch.arange(24, dtype=a.t.DT).reshape(1, 4, 3, 2)
        clean = state.clone()
        query = torch.tensor([[[1.0, 0.0, -2.0]]], dtype=a.t.DT).expand(1, 4, 3)
        tmp, stored = a.g.o.read(state, query, effect, "temporary")
        direct, _ = a.g.o.read(state, query, effect, "direct")
        torch.testing.assert_close(stored, clean, rtol=0, atol=0)
        torch.testing.assert_close(tmp, direct, rtol=0, atol=1e-13)

    def test_invalid_query(self):
        with self.assertRaises(ValueError):
            a.correction(torch.tensor([3]), False)
        with self.assertRaises(ValueError):
            a.drive(None, torch.zeros((2, 12), dtype=torch.long))
