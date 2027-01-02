"""Tiny artificial inputs for the regime estimator, no generated episodes."""

import unittest
from fractions import Fraction

from rtm_repair_memodaydory_basin_law import profile, readout
from test_repair_memodaydory_basin_prior import example
from test_repair_memodaydory_tide_bayes import check, toy

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_basin_policy as policy
    import rtm_repair_memodaydory_tide_native as native
    import test_repair_memodaydory_tide_native as small


def record():
    row = toy()
    row.update(
        example(
            4,
            [
                (((0, 1), 0), ((0, 1), 0)),
                (((2,), 1), ((2,), 0)),
                (((0,), 0), ((1,), 0)),
                (((0, 1), 1), ((1,), 1)),
            ]
            * 2,
        )
    )
    return row


class Law(unittest.TestCase):
    def test_revision(self):
        r = record()
        w = (7, 1, 1, 1)
        k, _ = profile(r, w)
        pair = check(r["options"][k], 1)
        p = readout(r, w, k, pair)
        self.assertEqual(p, readout(r, w, k, pair, "restored"))
        self.assertEqual(readout(r, w, k), readout(r, w, k, pair, "withdrawn"))
        with self.assertRaises(ValueError):
            readout(r, w, k, check(r["x"], 0))


@unittest.skipIf(torch is None, "requires torch")
class Model(unittest.TestCase):
    def test_exact_ratio(self):
        v = (0.1, 0.2, 0.3, 0.4)
        a = policy.ratios(v)
        self.assertEqual(Fraction(a[0], a[2]), Fraction(v[0]) / Fraction(v[2]))
        self.assertGreater(policy.as_float(Fraction(1, 2) + Fraction(1, 2**64)), 0.5)

    def test_round_trip(self):
        fixture = small.TideNative()
        fixture.setUp()
        rows = [record() for i in range(12)]
        obs = [check(1, 1)] * 12
        data = native.prepare(
            fixture.net, fixture.x, native.fit(fixture.net, fixture.train)
        )
        models = {
            arm: policy.train(
                data, rows, obs, [1] * 12, 992201, direct=arm == "direct", steps=2
            )
            for arm in ("internal", "direct")
        }
        choose, mix = policy.choose(rows, data, models)
        self.assertEqual(choose["fixed"], "1" * 24)
        torch.testing.assert_close(
            torch.from_numpy(mix["mix_internal"]), torch.from_numpy(mix["mix_folded"])
        )

        def lookup(i, k):
            u = rows[i]["options"][int(k)]
            return check(u, int(u == 1))

        pred, x = policy.forecast(rows, mix, choose, lookup)
        self.assertEqual(set(pred), set(policy.ARMS))
        self.assertEqual(x["internal"].tobytes(), x["restored"].tobytes())
        self.assertEqual(pred["before"], pred["withdrawn"])
