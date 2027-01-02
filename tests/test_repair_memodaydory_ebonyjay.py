import unittest

import numpy as np
import rtm_repair_memodaydory_ebonyjay as e


class Compact(unittest.TestCase):
    def test_read(self):
        rng = np.random.default_rng(78194010)
        param = e.a.params()
        w = e.d.draw(rng, 20, "brief")
        s, ids, _ = e.record(w, param)
        row, _ = e.build(s, param, ids)
        for j in (-1, 0, 1):
            y = np.full(len(s), j)
            x = np.zeros((len(s), 4, 3))
            x[np.arange(len(s)), ids // 2, 1 + ids % 2] = y
            q = e.f.assimilate(s, x, e.f.law(param, 7)[0]) @ param[1]
            v, u = e.revise(row, y)
            np.testing.assert_allclose(v, e.f.read(q, param), atol=1e-11)
            np.testing.assert_allclose(u, e.f.evidence(q), atol=1e-11)
            np.testing.assert_array_equal(np.sign(v), e.unpack(e.pack(row), y))

    def test_ternary(self):
        base = np.ones((3, 4, 3))
        row = e.Memory(base * 0, base, np.zeros(3), None, None)
        out = e.unpack(e.pack(row), np.array([-1, 0, 1]))
        np.testing.assert_array_equal(out[:, 0, 0], [-1, 0, 1])
