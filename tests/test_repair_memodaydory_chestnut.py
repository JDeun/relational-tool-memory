import unittest

import rtm_repair_memodaydory_chestnut as c


class TestChestnut(unittest.TestCase):
    def test_control(self):
        a, b = [1, -1, 1, -1, -1], [1, 1, -1, 1, 1]
        self.assertEqual(c.archive([a, b]), c.archive([b, a]))
        self.assertNotEqual(c.archive([a, b]), c.archive([b]))
        self.assertEqual(c.archive([]), (1,) * 8)

    def test_soft(self):
        w = (1,) + (0,) * 7
        self.assertEqual(c.transfer(w, "soft"), (9,) + (1,) * 7)
        for k, m in zip(("role", "bias", "wire"), (4, 2, 1), strict=True):
            self.assertEqual(
                c.transfer(w, k), tuple(int(i in (0, m)) for i in range(8))
            )

    def test_map(self):
        leaf = c.tree((1,) * 8, "soft_map", 0)
        self.assertEqual(leaf["w"], (1,) + (0,) * 7)
        self.assertEqual(len(leaf["policy"]), 8)
        with self.assertRaises(ValueError):
            c.transfer(leaf["w"], "unknown")
