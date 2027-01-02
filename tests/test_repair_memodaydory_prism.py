import unittest

import rtm_repair_memodaydory_prism as x


class PrismTests(unittest.TestCase):
    def test_project_and_reverse(self):
        base = ((1, 3), (2, 4))
        q = (2, 1)
        for plan in x.PLANS:
            state = x.State(base)
            state.push(plan[0], 3, (1, -1), (1, 2))
            self.assertEqual(state.read(q), (7, 16))
            state.push(plan[1], 2, (1, 1), (2, -1))
            self.assertEqual(state.read(q), (19, 10))
            count = x.costs(2, 2, plan, 1)
            self.assertEqual((state.mul, state.slots()), (count["mul"], count["slots"]))
            state.pop()
            self.assertEqual(state.read(q), (7, 16))
            state.pop()
            self.assertEqual(state.read(q), (4, 10))
            self.assertEqual(state.slots(), 0)

    def test_amplitude_denominator(self):
        # Two values, 1 and 1/2, encoded with a shared denominator 8*4.
        self.assertEqual(x.followup((32, 16), 4), 20)
        with self.assertRaises(ArithmeticError):
            x.followup((32, 17), 4)

    def test_mixed_count(self):
        # Four first-term reads, three second-term reads.
        budget = x.costs(2, 1, "CP", 3)
        self.assertEqual(budget["write_mul"], 1)
        self.assertEqual(budget["read_mul"], 4 * 3 + 3 * 4)
        self.assertEqual(budget["slots"], 1)
        self.assertEqual(x.costs(2, 1, "PC", 3)["mul"], 1 + 4 * 4 + 3 * 3)

    def test_matrix_reapplication(self):
        pair = x.costs(2, 1, "MM", 3)
        self.assertEqual((pair["mul"], pair["slots"]), (6, 2))
        self.assertEqual(pair["undo2_redo2_mul"], 6)
        single = x.costs(2, 1, "PM", 3)
        self.assertEqual(single["undo2_redo2_mul"], 3)
        self.assertEqual(x.costs(2, 1, "MC", 3)["slots"], 3)

    def test_equal_frontier_points(self):
        def point(m, s):
            return {"mul": m, "slots": s}

        scores = {
            "A": point(1, 3),
            "B": point(2, 2),
            "C": point(1, 3),
            "D": point(2, 3),
        }
        self.assertEqual(x.frontier(scores), ["A", "B", "C"])
