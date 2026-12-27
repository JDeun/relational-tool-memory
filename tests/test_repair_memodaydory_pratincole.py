"""Small hand-constructed policy trees only."""

import unittest

import rtm_repair_memodaydory_pratincole as p


def leaf(path, answer):
    return p.g.Leaf(tuple(k for k, _ in path), path, answer, answer, ())


class PratincoleTests(unittest.TestCase):
    def setUp(self):
        # Known latent state has z[1] = 0, hence independent fair signs.
        self.initial = (1,) + (0,) * (len(p.g.STATES) - 1)
        self.x, self.y = (1, 1), (1, 2)
        self.n = 32 ** len(p.SLOTS)

    def test_same_answer_needs_no_reads(self):
        tree = [leaf({self.x: s}, 1) for s in p.g.SIGNS]
        self.assertEqual(p.frontier(self.initial, {}, tree), ((self.n, 0),) * 3)

    def test_known_receipt_is_free(self):
        tree = [leaf({self.x: s}, s) for s in p.g.SIGNS]
        votes, reads = p.partition(self.initial, {self.x: -1}, tree)
        self.assertEqual(votes, {-1: self.n // 2})
        self.assertEqual(reads, {0: self.n // 2})

    def test_conditional_second_lookup(self):
        tree = [leaf({self.x: -1}, -1)] + [
            leaf({self.x: 1, self.y: s}, s) for s in p.g.SIGNS
        ]
        baseline = (3 * self.n // 4, 0)
        self.assertEqual(
            p.frontier(self.initial, {}, tree),
            (baseline, baseline, (self.n, 3 * self.n // 2)),
        )

    def test_any_visit_order(self):
        tree = [leaf({self.x: a, self.y: b}, b) for a in p.g.SIGNS for b in p.g.SIGNS]
        self.assertEqual(p.frontier(self.initial, {}, tree)[1], (self.n, self.n))
