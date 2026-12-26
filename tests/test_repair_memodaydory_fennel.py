import unittest

import rtm_repair_memodaydory_fennel as f


class Fennel(unittest.TestCase):
    def test_uninformative(self):
        law = f.rates(
            {"stats": [[2] + [1] * 8 for _ in range(32)], "port": 1, "cause": "common"}
        )
        for a in f.grid(law, f.F(1, 2)):
            self.assertEqual(a["policy"], [0] * 14)
            self.assertEqual(a["mass"][0], [f.F(1, 128)] * 4)

    def test_control(self):
        rows = [[1] * 4] + [[1, 1, 0, 0], [0, 0, 1, 1]] * 6
        rows[3], rows[4] = [1, 0, 0, 0], [0, 1, 1, 1]
        rows[1:3] = [[1, 1, 1, 1], [0, 0, 0, 0]]
        self.assertEqual(f.decide(rows)[0], 2)
        self.assertEqual(f.decide(rows, True)[0], 3)

    def test_forced(self):
        data = {
            "stats": [[4] + [2] * 8 for _ in range(32)],
            "port": 0,
            "cause": "forward",
        }
        for i, (_, _, l, c, u) in enumerate(f.CONTROLS):
            data["stats"][i][6] = 4 if l == 1 and c * u == 1 else 0
        link = f.rates(data)[1, -1, 1][2][1]
        self.assertGreater(link[0], link[1])
        self.assertEqual(link[2], link[3])
