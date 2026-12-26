import unittest
from unittest.mock import patch

import rtm_carry_online_budget_confirmation_source_copies_forecast as f


class TestNewObservations(unittest.TestCase):
    def test_inputs_have_no_target(self):
        calls = []

        def mock(row, bits, toggle, marker, *, target=False):
            self.assertFalse(target)
            calls.append(marker)
            return toggle ^ ((bits >> 4) & row[4]) ^ ((bits >> 5) & row[5])

        with patch.object(f.tools, "_execute", side_effect=mock):
            for axis in range(2):
                for bits in (16, 32):
                    for index in range(8):
                        y = f.observe(0, bits, 0, axis, index)
                        self.assertEqual(y[9:], [index >> j & 1 for j in range(3)])
        self.assertEqual(len(calls), 12 * 32)

    def test_schedule(self):
        x = f.schedule()
        self.assertEqual(len(set(x)), f.N)
        self.assertEqual(x, f.schedule())
