import unittest

import rtm_repair_memodaydory_pansy as p


class TestPansy(unittest.TestCase):
    def test_short_weights(self):
        self.assertEqual(p.weights(((1,), (0,))), (6, 5, 40, 12))

    def test_condition_on_error(self):
        tape = ((0,), (1,))
        self.assertEqual(p.events(tape, (1, 0, 0, 0)), (23, 1, 8))
        self.assertEqual(p.events(tape, (0, 1, 0, 0)), (30, 1, 1))
        self.assertEqual(p.events(tape, (0, 0, 1, 0)), (16, 8, 8))

    def test_change_only_first(self):
        tape = ((0, 1), (1, 1))
        new = p.changed(tape, 1)
        self.assertEqual(new, ((0, 1), (0, 1)))
        self.assertEqual(p.changed(new, 1), tape)

    def test_policy_branches(self):
        self.assertEqual(p.policy((1, 0, 1, 0)), [1, [1, -1]])
        self.assertEqual(p.policy((1, 1, 1, 1)), [0, [-1]])
