import unittest

import rtm_repair_memodaydory_driftlark as t


class NoRoleLeak(unittest.TestCase):
    def test_prior(self):
        rng = t.np.random.default_rng(9103978)
        (raw, _x, base, z), (arms, _key) = next(t.site(rng, t.h.TEST[3], True, 1))
        self.assertTrue(
            t.np.allclose(arms["reset"], t.np.einsum("i,iajk->ajk", t.m.soft(base), z))
        )
        self.assertEqual(raw.shape, (9, 8))

    def test_fit(self):
        t.torch.set_num_threads(1)
        rng = t.np.random.default_rng(9103981)
        system, _ = t.fit(
            9103982, rng, 1, lambda r: t.site(r, t.h.TEST[0], True, 4, True)
        )
        rows = t.evaluate(system, t.site(rng, t.h.TEST[3], False, 2))
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(set(t.MODES) <= set(row) for row in rows))
