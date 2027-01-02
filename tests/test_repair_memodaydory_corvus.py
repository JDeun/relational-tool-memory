import unittest

import rtm_repair_memodaydory_corvus as c


class CorvusTest(unittest.TestCase):
    def test_reflect(self):
        self.assertEqual(c.reflect("F", "Z 0/1"), "Z 1/0")
        self.assertEqual(c.reflect("Z", "Z 0/1"), "Z 0/1")
        self.assertEqual(c.reflect("joint", "E 01/11"), "E 10/00")
        self.assertEqual(c.reflect("joint", "stop 10"), "stop 11")
        self.assertEqual(c.reverse_bins((1, 2, 3, 4, 5, 6)), (3, 2, 1, 6, 5, 4))

    def test_linear(self):
        sample = (4, -1, 2, 1, 3)
        for kind in ("joint", "F", "Z"):
            names, perm, forms = c.coefficients(kind)
            self.assertEqual(
                c.scores(sample, forms),
                [c.d.scores(kind, name, sample)[-1] for name in names],
            )
            self.assertEqual(sorted(perm), list(range(len(names))))

    def test_tie(self):
        self.assertEqual(c.choices([7, 7, 0], [1, 0, 2]), (0, 1))
        self.assertEqual(c.choices([7, 6, 0], [1, 0, 2]), (0, 0))

    def test_same_prior(self):
        trial = (3, 0, 0, 0, 0)
        groups = [trial] * len(c.ENVIRONMENTS)
        full = (3 * len(groups), 0, 0, 0, 0)
        rows = c.comparisons([(full, groups)], "F", 1)
        self.assertEqual(rows[0]["known"]["net"], c.Q(1, 2))
        self.assertEqual(rows[0]["full_minus_omitted"], 0)
        self.assertEqual(rows[0]["known_minus_omitted"], 0)

    def test_shift(self):
        positive = (3, 3, 3, 3, 3)
        negative = (3, -3, 3, -3, 3)
        groups = [positive] + [negative] * (len(c.ENVIRONMENTS) - 1)
        full = tuple(map(sum, zip(*groups, strict=True)))
        rows = c.comparisons([(full, groups)], "F", 1)
        self.assertEqual(rows[0]["known_minus_omitted"], 1)
        self.assertEqual(rows[0]["omitted"]["net"], -c.Q(1, 128))
        self.assertEqual(rows[1]["known_minus_omitted"], 0)
