import unittest

import rtm_repair_memodaydory_willowduskchat as m


class Link(unittest.TestCase):
    def test_balance(self):
        model = m.a.c.fit(186356001)
        for k in range(8):
            v = m.trial(186356101 + k, k, model, 48)["info"]
            self.assertEqual(sum(v["link"][4:]), v["timing"][2])

    def test_discrete(self):
        z = m.np.array([1.0, -1.0, 1.0, -1.0])
        ref = m.np.ones((4, 4))
        output = m.np.array(
            [[1, 1, 1, 1], [1, 1, 1, -1], [1, 1, -1, -1], [-1, -1, -1, -1]]
        )
        answers, _ = m.decode(m.np.arange(4), ref, output, z)
        self.assertEqual(answers["memory"].tolist(), [1, -0.5, 0, 1])

    def test_empty(self):
        _y, c = m.link(m.np.zeros(4, bool), m.np.zeros(4), 186356201, 1)
        self.assertEqual(sum(c), 0)
