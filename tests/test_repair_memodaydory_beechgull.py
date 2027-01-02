import unittest

import rtm_repair_memodaydory_beechgull as t


class Pooled(unittest.TestCase):
    def test_endpoints(self):
        rng = t.np.random.default_rng(9104871)
        (row, logs, mass), (arms, _) = next(t.site(rng, t.h.TEST[3], True, 1))
        self.assertTrue(t.np.allclose(logs.sum(1), 0))
        for k, p in [
            ("site", mass[0]),
            ("mix", mass[1]),
            ("reset", mass[:2].sum(0)),
            ("reverse", mass[0] + mass[2]),
        ]:
            self.assertTrue(
                t.np.allclose(arms[k], t.np.einsum("i,iajk->ajk", p / p.sum(), row[-1]))
            )

    def test_permutation(self):
        t.torch.set_num_threads(1)
        rng = t.np.random.default_rng(9104872)
        system, _ = t.fit(
            9104873, rng, 1, lambda r: t.site(r, t.h.TEST[1], False, 6, True)
        )
        net, models, scale = system
        (row, logs, mass), _ = next(t.site(rng, t.h.TEST[3], True, 1))
        pack, _ = t.prep(net, [(row, hist, mass) for hist in (logs, logs[::-1])], scale)
        for mode, params in models.items():
            p, _ = t.forward(net, pack, t.torch.arange(2), mode, params)
            self.assertTrue(t.torch.allclose(p[0], p[1]))
