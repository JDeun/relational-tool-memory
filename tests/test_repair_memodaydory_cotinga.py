import unittest

import rtm_repair_memodaydory_cotinga as c


class CotingaTest(unittest.TestCase):
    def test_source_only(self):
        point = (9, 0, 16, 0, 16)
        errors = (4, 6, 5)
        table = c.scores(point, errors)
        self.assertEqual(table, c.expand(point, errors))
        self.assertEqual(table[1], 9 * c.DEN // 16)
        self.assertEqual(table[3], 3 * c.DEN // 4 - c.FEE)
        self.assertEqual(c.RULES[c.best(table)], (1, (0, 1)))

    def test_nontrivial_finish(self):
        point = (9, 12, 1, 13, 5)
        errors = (7, 4, 6)
        self.assertEqual(c.scores(point, errors), c.expand(point, errors))
        self.assertEqual(c.best((17, 17, 0)), 0)
        self.assertEqual(c.best((17, 17, 0), [1, 2]), 1)

    def test_constant(self):
        values = c.scores((8, 0, 4, 8, 8), (0, 8, 8))
        self.assertEqual(c.best(values), 0)
        self.assertEqual(set(values[2:]), {c.DEN // 2 - c.FEE})
