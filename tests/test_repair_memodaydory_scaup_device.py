import unittest

import rtm_repair_memodaydory_scaup_device as d


class Device(unittest.TestCase):
    def test_isolation(self):
        self.assertEqual(d.probes(1, 0, 1, [0, 1, 0, 1]), [1, 0, 1, 1])
        self.assertEqual(d.contrast(1, 1, 0, 0, 1), (0, [0, 1, 0]))
        self.assertEqual(d.contrast(1, 0, 1, 0, 0), (0, [1, 1, 0]))
        self.assertEqual(d.contrast(1, 0, 3, 0, 0), (1, [1, 1, 1]))

    def test_separate(self):
        for ko in (0, 1):
            self.assertEqual(len({n[ko] for group in d.NAMES for n in group}), 16)
            for j in range(2):
                self.assertEqual(
                    len({d.command(j, ko, a, b) for a in range(2) for b in range(2)}), 4
                )

    def test_guard(self):
        with self.assertRaises(ValueError):
            d.build(b"", False, "train")
