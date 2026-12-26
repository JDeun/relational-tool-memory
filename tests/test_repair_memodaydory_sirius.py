import unittest

import rtm_repair_memodaydory_sirius as s


class Check(unittest.TestCase):
    def test_future(self):
        self.assertEqual(s.paths(((1, 1),), (0,), 1), ((16, 208), (784, 592)))

    def test_joint(self):
        self.assertEqual(s.paths(((1, 3), (5, 7)), (0, 1), 0), ((6, 10),))

    def test_merge(self):
        out = [((1, 2),), ((5, 0),), ((2, 3),)]
        ids, new = s.merge(out, 2, lambda x: x, lambda x: max(x[0]))
        self.assertEqual(ids, [1, 0, 1])
        self.assertEqual(new, [((5, 0),), ((3, 5),)])

    def test_tie(self):
        ids, _ = s.merge([((1, 0),)] * 3, 2, lambda x: x, lambda x: sum(x[0]))
        self.assertEqual(ids, [1, 1, 0])

    def test_complete(self):
        tab = s.make_table(None, (0,), 2, 4, True)
        self.assertEqual(tab.lookup([1, 0]), 2)
        self.assertEqual(len(tab.decoder), 4)

    def test_cost(self):
        class Book:
            def raw(self, q):
                return (0, 0, 0, 2, 0, 0, 0, 1)

        self.assertEqual(s.utility(Book(), ((1, 2), (3, 1))), 11)
