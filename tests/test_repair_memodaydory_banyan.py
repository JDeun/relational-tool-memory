import unittest

import rtm_repair_memodaydory_banyan as b


class Banyan(unittest.TestCase):
    def test_histogram(self):
        self.assertEqual(b.histogram(1, 3, 3), [8, 12, 6, 1])

    def test_choice(self):
        self.assertEqual(b.follow("6.1....", (-1, -1, 1, -1)), ((-1, 1, -1), 1))
        self.assertEqual(b.follow("4.5..03", (1, -1, 1, -1)), ((-1, -1, 1), 2))
        with self.assertRaises(ValueError):
            b.follow("4.4..03", (1, -1, 1, -1))

    def test_atoms(self):
        rows, n = b.atoms(1746099, b.F(1, 2))
        self.assertEqual(len(rows), 2048)
        self.assertEqual(2 * sum(m for _, _, a, m in rows if a[0] == 1), n)
