import unittest

import rtm_repair_memodaydory_francium as f


class TestFrancium(unittest.TestCase):
    def test_grid(self):
        rows = list(f.grid(2))
        self.assertEqual(len(set(rows)), 10)
        self.assertTrue(all(sum(r) == 2 and min(r) >= 0 for r in rows))

    def test_probe(self):
        row = (1, 1, 1, 1)
        self.assertEqual(f.probe(row, "N", 1), (3, 1, 1, 3))
        self.assertEqual(f.probe(row, "P", -1), (3, 3, 1, 1))
        self.assertEqual(f.probe(row, "C", 1), (1, 5, 1, 5))
        with self.assertRaises(ValueError):
            f.probe(row, "N", 0)

    def test_ties(self):
        sig = f.signature((5, 5, 5, 5))
        self.assertEqual(sig[f.OBS.index((0, -1, -1))], (1, 1, 1, -1))
        self.assertEqual(sig[f.OBS.index((2, -1, -1))], (-1, 1, 1, -1))

    def test_pure(self):
        sig = f.signature((0, 0, 0, 20))
        self.assertEqual(sig[f.OBS.index((-2, 1, -1))], (1, -1, 1, -1))
        self.assertEqual(sig[f.OBS.index((0, 1, 1))], (1, 1, 1, 1))

    def test_scale(self):
        table = {r: f.evidence(r) for r in [(1, 1, 1, 1), (2, 2, 2, 2)]}
        self.assertEqual(f.partition(table, "NPC")["classes"], 1)
        self.assertIsNone(f.witness(table, "N"))


if __name__ == "__main__":
    unittest.main()
