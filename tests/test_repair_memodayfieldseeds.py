"""R9295 seed isolation across histories, purposes and previous panels."""

import unittest

import numpy as np
import rtm_repair_memodayfieldseeds_measure as m

eq = np.testing.assert_array_equal


class FieldSeedsTest(unittest.TestCase):
    def test_old_schedule_reused_seeds_across_histories(self):
        # Every column was individually unique, but a 100-row shift reused it.
        old = np.arange(256)[:, None] + [9276600, 9276700, 9276800]
        eq(old[100:, 0], old[:-100, 1])
        eq(old[100:, 1], old[:-100, 2])
        eq(old[200:, 0], old[:-200, 2])
        self.assertEqual(np.unique(old).size, 456)
        self.assertEqual(np.unique(m.streams()).size, 768)

    def test_four_registered_blocks_in_history_test_tie_order(self):
        seeds = m.streams()
        self.assertEqual(seeds.shape, (256, 3))
        self.assertEqual(seeds.dtype, np.dtype(np.int64))
        for block, first in enumerate((9278000, 9278400, 9278800, 9279200)):
            rows = seeds[64 * block : 64 * (block + 1)]
            for role, offset in enumerate((0, 100, 200)):
                start = first + offset
                eq(rows[:, role], np.arange(start, start + 64))

    def test_disjoint_from_every_earlier_panel_and_control_stream(self):
        current = set(m.streams().ravel())
        for stage, first, count in (
            (9274, 9275000, 64),
            (9277, 9275400, 64),
            (9280, 9275800, 64),
            (9286, 9276600, 256),
        ):
            previous = {
                first + offset + row for offset in (0, 100, 200) for row in range(count)
            }
            with self.subTest(stage=stage):
                self.assertEqual(len(previous), 456 if stage == 9286 else 192)
                self.assertTrue(current.isdisjoint(previous))
        self.assertTrue(current.isdisjoint({929504, 929601}))
