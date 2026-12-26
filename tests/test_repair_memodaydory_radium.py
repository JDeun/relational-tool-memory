import unittest

import rtm_repair_memodaydory_radium as r


class Radium(unittest.TestCase):
    def test_blend(self):
        self.assertEqual(r.blend({"x": 0}, {"x": 4}, r.Q(1, 4)), {"x": 1})

    def test_cost(self):
        self.assertEqual(r.charge({"net": 0}, 1)["after"]["16"], -r.Q(1, 8192))

    def test_hold(self):
        x = r.evaluate(
            [(0, 1, 3)],
            {"sign": [1], "policy": [[0, 0]]},
            [(0, 0, 0, 0)],
            [0],
            False,
            2,
        )
        self.assertEqual(x["hit"], r.Q(39, 64))
        self.assertEqual(x["net"], 0)

    def test_all(self):
        model = {"sign": [1], "policy": [[0, 0]]}
        for q in (0, 1):
            x = r.evaluate([(q, 1, 3)], model, [(1, 1, 0, 0)], [0], True, 2)
            self.assertEqual(x["hit"], r.Q(3 if q else 5, 8))
            self.assertEqual(x["fix"] + x["lose"], r.Q(1, 2))

    def test_permutation(self):
        with self.assertRaises(ValueError):
            r.check_map(list(range(240)))
