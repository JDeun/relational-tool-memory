import unittest

import rtm_repair_memodaydory_mackerel as m

k = m.k


def lane(value, i):
    return (value >> (16 * i)) & 65535


class Escape(unittest.TestCase):
    def test_finite_unused(self):
        for fmt in k.FORMATS.values():
            value = m.marker(fmt)
            self.assertTrue(fmt.finite(value))
            self.assertEqual(k.encode(fmt, k.SIGN + fmt.unit, 0, fmt.unit), value - 1)
            with self.assertRaises(ValueError):
                k.decode(fmt, value, fmt.unit)
            with self.assertRaises(ValueError):
                m.encode(fmt, [fmt.limit, 0, 0], 0)

    def test_scalar_lane_agreement(self):
        for fmt in k.FORMATS.values():
            for row in ((0, k.SIGN, 1), (k.SIGN + 1, fmt.unit, k.SIGN + fmt.unit)):
                for start in (0, 1):
                    batch = m.encode(fmt, row, start)
                    for i in range(8):
                        for j, word in enumerate(row):
                            expected = (
                                k.encode(fmt, word, (i >> j) & 1, fmt.unit)
                                if j >= start
                                else word
                            )
                            self.assertEqual(lane(batch.cells[j], i), expected)
                    self.assertFalse(m.check_row(fmt, row, start))

    def test_original_can_equal_marker(self):
        for fmt in k.FORMATS.values():
            row = [m.marker(fmt), 0, k.SIGN]
            self.assertTrue(m.check_row(fmt, row, 0))
            self.assertFalse(m.check_row(fmt, row, 1))
            row[1] = row[0]
            self.assertTrue(m.check_row(fmt, row, 1))
            self.assertTrue(m.check_row(fmt, row, 0))

    def test_other_slot_overflow_and_c_release(self):
        for fmt in k.FORMATS.values():
            row = [k.SIGN, fmt.limit - 1, k.SIGN + fmt.limit - 1]
            batch = m.encode(fmt, row, 0)
            c, gap = m.first(fmt, batch)
            self.assertEqual(gap.old, k.SIGN * m.ONES)
            cells, x, w = m.finish(fmt, gap, 0)
            for i in range(8):
                self.assertEqual([lane(z, i) for z in cells], row)
                self.assertEqual(lane(batch.extra, i), i)
                self.assertEqual(lane(gap.extra, i), i >> 1)
                self.assertEqual(
                    [lane(z, i) for z in (c, x, w)], [(i >> j) & 1 for j in range(3)]
                )

    def test_array_access(self):
        self.assertEqual(m.size(m.locator(8, [3])), 0)
        self.assertEqual(m.size(m.locator(8, list(range(8)))), 0)
        self.assertEqual(list(m.locator(7, [0, 2, 5])), [0, 0, 1, 0, 0, 2, 0])
        self.assertEqual(m.size(m.locator(300, list(range(257)))), 600)
        with self.assertRaises(ValueError):
            m.storage(4, 5)

    def test_count_payload(self):
        row = m.storage(16, 1)
        self.assertEqual(row["bits"], {"escape": 18, "bitmap": 18, "direct": 32})
        self.assertEqual(row["bytes"], {"escape": 3, "bitmap": 3, "direct": 4})
        row = m.storage(24, 5)
        self.assertEqual(row["before_c_bits"]["escape"], 95)
        self.assertEqual(row["ordinal_bytes"], 24)
        self.assertEqual(row["indexed_bytes"]["escape"], 39)
        self.assertEqual(row["compact_bytes"]["escape"], 12)
        self.assertEqual(row["cursor_bits"], 3)

    def test_short_sweep(self):
        t = m.sweep(16)
        self.assertEqual(t["checked"], 17)
        self.assertEqual(
            t["comparisons"]["bits"]["bitmap"], [[0, 0, -1], [1, 1, 0], [2, 16, 1]]
        )
        self.assertEqual(
            t["comparisons"]["indexed_bytes"]["two_slot"][-1], [16, 16, "can_cost_more"]
        )
