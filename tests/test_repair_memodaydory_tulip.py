import unittest

import rtm_repair_memodaydory_tulip as t


class TestTapes(unittest.TestCase):
    def test_one_bit_per_axis(self):
        self.assertEqual(t.weights(((0,), (1,))), (9, 9, 1, 9))

    def test_contingent_answer_order(self):
        self.assertEqual(t.optimize((1, 0, 1, 0)), ([1, [1, -1]], 2, 2))
        self.assertEqual(t.optimize((1, 1, 1, 1)), ([0, [-1]], 2, 0))

    def test_resume(self):
        tape = ((1, 0), (0, 1))
        tree = [0, [-1, [1, None, None], None], None]
        pos, edits = t.walk(tree, tape, (1, 1), True)
        self.assertEqual(pos, (2, 1))
        self.assertEqual(t.walk(edits[0], tape, pos, False)[0], (2, 2))
        with self.assertRaises(ValueError):
            t.walk([0, None, None], tape, pos, False)

    def test_edit_reopens(self):
        check = t.verifier([[0, 0, 0], [0, 0, 1], [0, 0, 0]])
        tape = ((1, 1), (1, 0))
        self.assertEqual(check(tape, (2, 1), None), 0)
        with self.assertRaises(ArithmeticError):
            check(tape, (2, 1), 0)
        self.assertEqual(check(tape, (2, 2), 0), 0)
