import unittest

import numpy as np
import rtm_repair_memodaydory_duskrockwarbler as r


class TestHandoff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = r.bundle(*r.d.train(151961001, True, n=2048)[:4])

    def sample(self):
        return r.b.Tool(np.random.default_rng(151961002), (256, 2), r.d.CASES[-1], 6)

    def test_control(self):
        out = r.trial(151961003, r.d.CASES[6], self.model, n=256)
        self.assertTrue(all(y == out["hits"][0] for y in out["hits"]))

    def test_every_record(self):
        records = np.tile(np.arange(64, dtype=np.uint8), (6, 1))
        log = r.unpack(records)
        np.testing.assert_array_equal(records, r.pack(log))
        idx = r.c.address(log)
        changed, x = r.flip(records, idx)
        np.testing.assert_array_equal(r.c.address(r.unpack(changed)), x)
        buf, y = r.flip(changed, x)
        np.testing.assert_array_equal(records, buf)
        np.testing.assert_array_equal(idx, y)

    def test_score(self):
        t = self.sample()
        p, _w, plan, R, W = self.model
        _, idx = r.b.prefix(t, plan)
        obs = r.c.symbol(*t.read(5))
        both, _n, _y = r.b.ending(plan, idx, obs, p)
        raw = r.cross(r.compact(both[:, 0]), r.compact(both[:, 1]), W)
        v, x, z, s = r.d.coords(both[:, 0], both[:, 1], R)
        np.testing.assert_allclose(
            np.array(raw[1:]) / v,
            r.a.contrasts(x / v, z / v, s / v),
            rtol=0,
            atol=2.0e-13,
        )

    def test_order(self):
        self.assertEqual(len(set(r.schedule())), 48)

    def test_service(self):
        for arm in r.ARMS:
            y = r.exercise(self.sample(), self.model, arm)
            self.assertEqual(len(y[0]), 8)

    def test_no_charge_for_missing_information(self):
        t = self.sample()
        p, _, plan, _R, W = self.model
        _, idx = r.b.prefix(t, plan)
        obs = np.full_like(idx, 2)
        coin = t.coins[5][:, 0]
        np.testing.assert_array_equal(r.choose(plan, idx, obs, p, coin, W), coin)
