import unittest

import rtm_repair_memodaydory_tapir as p
import torch


class MultipleCorrections(unittest.TestCase):
    def test_first_record_only(self):
        layout = (2, 3, 5)
        for edit, expected in (
            ((), [[2, -2], [-2, 2], [0, 0]]),
            ((0, 2), [[0, -4], [-2, 2], [-2, 2]]),
            ((0, 1, 2), [[0, -4], [0, 4], [-2, 2]]),
            ((1,), [[2, -2], [0, 4], [0, 0]]),
        ):
            writes = p.effects(layout, edit, 2)
            self.assertEqual(set(writes), set(layout))
            self.assertIsNone(writes.get(4))
            delta = torch.stack([writes[i] for i in layout])
            self.assertEqual((6 * delta[:, 0, 0]).tolist(), expected)
            self.assertTrue(torch.equal(delta[:, 0], delta[:, 1]))
            self.assertEqual(delta[:, :, 1:].count_nonzero().item(), 0)

    def test_schedule_preserves_uncorrected_tool(self):
        layout = (0, 8, 31)
        writes = p.effects(layout, (0, 2), 1)
        original = p.effects(layout, (), 1)
        self.assertTrue(torch.equal(writes[8], original[8]))
        self.assertFalse(torch.equal(writes[31], original[31]))
        self.assertFalse(torch.equal(writes[0], original[0]))

    def test_invalid_schedule(self):
        for layout, edit in (((0, 1, 1), (0,)), ((1, 3, 32), ()), ((1, 2, 3), (3,))):
            with self.assertRaises(ValueError):
                p.effects(layout, edit, 1)
        with self.assertRaises(ValueError):
            p.drive(None, torch.zeros((1, 31), dtype=torch.long), (1, 2, 3))
