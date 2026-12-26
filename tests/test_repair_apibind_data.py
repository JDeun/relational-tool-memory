import unittest

import numpy as np
import rtm_repair_apibind_data as d


class Panel(unittest.TestCase):
    def setUp(self):
        self.entries = [(f"A{i}", f"B{i}", str(i), str(i + 1)) for i in range(32)]
        self.index = np.array([[0, i % 2] for i in range(128)])
        self.old = {
            "route": np.zeros((64, 5), int),
            "objects": np.full((64, 2), "old"),
            "suffix": np.full(64, "old"),
            "key": [],
            "general": [],
        }

    def make(self):
        return d.panel(self.entries, self.index, self.old)

    def test_display(self):
        r = self.make()
        self.assertEqual(r["objects"].shape, (320, 2))
        self.assertTrue((r["objects"][:64] == "old").all())
        for (i, lang, o, s, _), names, q in zip(
            r["route"][64:], r["objects"][64:], r["suffix"][64:], strict=True
        ):
            pair = self.entries[i - 8]
            self.assertEqual(tuple(names), (pair[o], pair[1 - o]))
            self.assertIn(f"A. {pair[2 + s]}\nB. {pair[3 - s]}\n", q)
            self.assertIn("답" if lang else "Answer", q)

    def test_assignment(self):
        route = self.make()["route"][64:]
        np.testing.assert_array_equal(route[::2, 4], route[1::2, 4])
        np.testing.assert_array_equal(np.sort(route[::2, 4]), np.arange(128))
        np.testing.assert_array_equal(self.index[route[:, 4], 1], route[:, 1])

    def test_duplicate(self):
        self.entries[0] = self.entries[1]
        with self.assertRaises(ValueError):
            self.make()

    def test_bad_answer(self):
        self.entries[-1] = ("A", "B", "no", "no")
        with self.assertRaises(ValueError):
            self.make()
