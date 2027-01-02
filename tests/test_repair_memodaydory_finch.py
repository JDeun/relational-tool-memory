import unittest

import rtm_repair_memodaydory_finch as f


class Finch(unittest.TestCase):
    def test_neutral(self):
        law = (2, [[1] * 8 for _ in range(16)])
        a = f.grid(law, f.F(1, 3))
        self.assertEqual(len(a), 64)
        self.assertTrue(
            all(
                v["action"] == 0 and v["force"] == 1 and v["answers"] == [0] * 7
                for v in a
            )
        )

    def test_alias(self):
        law = (2, [[1] * 8 for _ in range(16)])
        h = (1, 1, 1, 1, -1, 1)
        v = f.masses(law, f.F(3, 4), h)
        self.assertEqual(v[1], v[0])
        self.assertEqual(v[2], [0] * 4)
        b = f.masses(law, f.F(3, 4), h, f.F(1, 2))
        self.assertEqual(b[1], [3 * x for x in b[2]])

    def test_predictor(self):
        law = (2, [[1] * 5 + [x + 1, 1, 1] for x, y, r, t in f.w.CONTROLS])
        h = (1, 1, 1, 1, 1, 0)
        v = f.decide(f.masses(law, f.F(1, 2), h))
        self.assertEqual(v["action"], 1)
        self.assertEqual(v["answers"][:3], [0, 0, 2])
