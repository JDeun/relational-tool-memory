import unittest

import rtm_repair_memodaydory_hazel as h


class Hazel(unittest.TestCase):
    def test_silent(self):
        self.assertEqual(h.route(["1......"] * 8, [1, 1, 1], self.fail), "1")

    def test_path(self):
        called = []

        def ask(j):
            called.append(j)
            return -1 if j == 0 else 1

        self.assertEqual(h.route(["45012.."] * 8, [1, 1, 1], ask), "0-1+2")
        self.assertEqual(called, [0, 1])

    def test_repeat(self):
        with self.assertRaises(ValueError):
            h.route(["44....."] * 8, [-1, 1, 1], lambda j: -1)

    def test_hidden(self):
        class Mask:
            def __getitem__(self, k):
                if k == slice(3, 6):
                    return [-1, -1, 1]
                if k == 9:
                    return 1
                raise AssertionError(k)

        self.assertEqual(h.run_event(["0......", "712...."], Mask()), "3+2")

    def test_index(self):
        self.assertEqual(
            h.route(["0......"] * 6 + ["3......"], [1, 1, -1], self.fail), "3"
        )
