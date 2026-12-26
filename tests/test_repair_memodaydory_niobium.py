"""NIOBIUM. Small integer checks without the full enumeration."""

import unittest

import rtm_repair_memodaydory_niobium as n


class TestNiobium(unittest.TestCase):
    def test_old_world(self):
        self.assertEqual(n.old(5, 1, 1)[-1], 3 * 3**5 * 3 * 5)
        self.assertEqual(n.count(2, 1, 3, 4), 6)

    def test_missing_reference_erases_directions(self):
        kernel = n.transitions(7, 0, False)
        self.assertEqual({v for row in kernel for v in row}, {100 * 15**7 * 135**7})
        weights = n.propagate(n.old(3, 1, -1), kernel)
        self.assertEqual(len(set(weights)), 1)

    def test_matched_reference(self):
        kernel = n.transitions(7, 0, True)
        self.assertEqual(kernel[-1][-1], (9 * 17**7 + 13**7) * (9 * 103**7 + 167**7))

    def test_conditional_mass(self):
        self.assertEqual(n.new_case(2, 1, 1)[-1][-1], 7 * 9 * 7 * 7)
        self.assertEqual(
            sum(sum(row[-1] for row in n.new_case(*case)) for case in n.CASES),
            n.CASE_DEN,
        )

    def test_uninformative_calibration(self):
        case = (0, -1, 1)
        weights = (1, 1, 1, 1)
        cells = n.propagate(weights, n.new_case(*case))
        scores, flags = n.evaluate(cells, n.direct(weights, case))
        self.assertTrue(flags["tie_hit"])
        self.assertFalse(flags["conflict"])
        self.assertEqual(scores["sign"], scores["hit"])
        mass = sum(cells)
        self.assertEqual(scores["sign"][0], (mass // 2,) * 3 + (7 * mass // 8,))

    def test_conflicting_majority(self):
        cells = tuple(int(w == 1 and (a, b) != (-1, -1)) for a, b, _, w in n.TRUTHS)
        scores, flags = n.evaluate(cells, ((1, 1, -1, 3), 3))
        self.assertTrue(flags["conflict"])
        self.assertEqual(scores["hit"][2], 3)
        self.assertEqual(scores["joint"][1], 1)

    def test_nontrivial_case(self):
        weights = (1, 3, 7, 2)
        case = (-2, 1, -1)
        scores, _ = n.evaluate(
            n.propagate(weights, n.new_case(*case)), n.direct(weights, case)
        )
        self.assertGreater(scores["joint"][1], 0)
