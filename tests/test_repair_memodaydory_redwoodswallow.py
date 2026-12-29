import unittest

import rtm_repair_memodaydory_redwoodswallow as e


class Bound(unittest.TestCase):
    def test_selected(self):
        model = e.a.c.fit(181156001)
        for k in range(8):
            e.trial(181156101 + k, k, model, 0.18, 48)

    def test_margin(self):
        x = e.np.tile([1.0, 0, 0, 0, 0], (2, 1))
        y = e.np.roll(x, 1, axis=1)
        span = e.np.array([[0.65, 0.1], [0.8, 0.9]])
        mask, _ = e.bank(span, [(x, y)])
        self.assertFalse(mask.any())
        mask, _ = e.bank(span + 0.0, [(x, x)])
        self.assertTrue(mask.all())
