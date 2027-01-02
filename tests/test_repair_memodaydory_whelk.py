import unittest

import rtm_repair_memodaydory_whelk as w


class Width(unittest.TestCase):
    def test_tie(self):
        self.assertEqual(w.choose((), -1, -1), (1, 1, 1))

    def test_one_signed_rule(self):
        self.assertEqual(w.circuit(((25, 2), (26, -1)))["states"], 2)
        self.assertEqual(w.circuit(((17, -2), (5, 1)))["states"], 1)

    def test_equal(self):
        self.assertEqual(w.circuit(((25, 1), (26, 1)))["states"], 3)

    def test_four(self):
        terms = ((17, 1), (25, -1), (18, 1), (26, 1))
        self.assertEqual(
            w.circuit(terms)["policy"], [(1, x, y) for x, y in w.HISTORIES]
        )

    def test_conditioning(self):
        self.assertEqual(w.width([(a, a, a) for a in w.S]), 1)
        self.assertEqual(w.width([(1, -1, 1), (1, -1, -1)]), 2)


if __name__ == "__main__":
    unittest.main()
