import unittest

import alias_lab as lab
import numpy as np


class Operators(unittest.TestCase):
    def test_all_calls(self):
        roles = range(5)
        for t in (*lab.PAST, *lab.NOW):
            c = lab.codes(roles, t)
            self.assertEqual(c[0], c[4])
        self.assertEqual(
            sum(lab.codes(roles, t)[0] != lab.codes(roles, t)[4] for t in lab.PROBES), 2
        )
        for t in lab.FINAL:
            self.assertEqual(len(set(lab.answers(roles, t))), 5)

    def test_changed(self):
        for n in (4, 5):
            b = lab.make(482301001 + n, n, per=4)
            np.testing.assert_array_equal(
                (b.current != b.original).sum(1), 2 * (b.kind % 2)
            )
            goals = np.take_along_axis(b.current.argsort(1), b.target, axis=1)
            actual, desired = b.deliver(goals)
            np.testing.assert_array_equal(actual, desired)
            edited = b.edited()
            np.testing.assert_array_equal(edited[:, 1:], b.old[:, 1:])
            np.testing.assert_array_equal(edited[:, 0, 1:], b.old[:, 0, 1:])
            self.assertTrue((edited[:, 0, 0] != b.old[:, 0, 0]).any(-1).all())

    def test_one_live_call(self):
        b = lab.make(482301002, 5, per=4)
        np.testing.assert_array_equal(b.call(np.full(16, -1)), np.full(16, -1))
        for j in range(5):
            self.assertTrue(
                (
                    b.call(np.full(16, j)) == b.codes[np.arange(16), b.current[:, j]]
                ).all()
            )
        self.assertRaises(ValueError, b.call, np.full(16, 5))
