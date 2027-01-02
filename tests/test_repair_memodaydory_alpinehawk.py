import unittest

import rtm_repair_memodaydory_alpinehawk as t


class Marginals(unittest.TestCase):
    def test_joint(self):
        rng = t.np.random.default_rng(803475)
        x, _ = t.s.scene(rng, (6, 0.4, 0.2))
        z, _ = t.pooled(x)
        self.assertTrue(t.np.allclose(z.sum(2), z.sum(2)[:, :1]))
