"""Small hand-constructed interventions, independent of experiment panels."""

import unittest

from rtm_repair_memodaydory_duet_posterior import choose, posterior


def pair(u, effect):
    return [(u, 0, 1), (u, 1, 1 ^ effect)]


class DuetPosterior(unittest.TestCase):
    def test_empty_prior_and_partial_input(self):
        p = posterior(3, [])
        self.assertEqual(p["causes"], tuple((j, k) for j in range(4) for k in (0, 1)))
        self.assertEqual((p["effect"], p["prob"]), (0.5, 0.5))
        self.assertEqual(posterior(3, [(0, 1, 1), (7, 0, 1)]), p)

    def test_polarity_and_anchor(self):
        for polarity in (0, 1):
            history = pair(0, polarity)
            prior = posterior(3, history)
            self.assertEqual(prior["causes"], tuple((j, polarity) for j in range(4)))
            self.assertEqual(prior["effect"], 0.5)
            complete = history + pair(19, 1)
            self.assertEqual(posterior(3, complete)["prob"], 0.5)
            for anchor in (0, 1):
                p = posterior(3, complete + [(3, 0, anchor)])
                self.assertEqual(p["effect"], 1.0)
                self.assertEqual(p["prob"], 1 - anchor)

    def test_withdraw_one_side_and_correct(self):
        base = pair(0, 1) + [(3, 0, 0)]
        records = base + pair(28, 1)
        self.assertEqual(posterior(3, records)["prob"], 0)
        self.assertEqual(posterior(3, records[:-1])["prob"], 0.5)
        self.assertEqual(posterior(3, base + pair(28, 0))["prob"], 1)
        self.assertEqual(posterior(3, iter(reversed(records)))["prob"], 0)

    def test_ambiguity_and_information_order(self):
        base = pair(0, 0) + [(3, 0, 0)]
        self.assertEqual(choose(3, base, [31, 21, 28]), 28)
        self.assertEqual(choose(3, base, [28, 19, 18]), 19)
        self.assertEqual(choose(3, base, [21, 31]), 21)
        self.assertEqual(choose(3, base[:-1], [28, 21]), 21)
        # A one-bit split removes one of four causes. For the three
        # remaining causes the target is true for j=1 only.
        p = posterior(3, base + pair(1, 0))
        self.assertEqual(p["prob"], 1 / 3)
        self.assertEqual(choose(3, base + pair(1, 0), [4, 2, 31]), 2)
        self.assertEqual(choose(3, base + pair(19, 1), [31, 4]), 4)

    def test_illegal_evidence(self):
        for bad in (
            [(3, 1, 1)],
            [(4, 0, 1)] * 2,
            [(3, 0, True)],
            [("1", 0, 1)],
            [(1, 1.0, 1)],
            [(0, 1, -1)],
            [(0, 2, 1)],
            [(32, 0, 0)],
            [(-1, 0, 0)],
            [(3, 0)],
            None,
            [object()],
            pair(1, 0) + pair(17, 1),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                posterior(3, bad)
        for x in (True, 3.0, 1, 19):
            with self.assertRaises(ValueError):
                posterior(x, [])

    def test_illegal_plans(self):
        for options in ([], [3], [0], [0, 2], [1, 1], [32], [True], None):
            with self.subTest(options=options), self.assertRaises(ValueError):
                choose(3, [(0, 1, 1)], options)
