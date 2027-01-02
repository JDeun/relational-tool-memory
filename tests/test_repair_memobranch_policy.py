import unittest

import numpy as np
import rtm_repair_memobranch_policy as p
from test_repair_memopos_policy import sample


def fake():
    rng = np.random.default_rng(7503)
    d, r = sample()
    d.update(p.src.sources())
    for x in r:
        for k in ("name", "function", "color"):
            x[k] = rng.normal(
                size=(32, 2, 2, 2, 2, 2) if k == "color" else (32, 2, 2, 2, 2)
            )
        x["channels"] = np.zeros((2, 1024, 4))
        for k in ["ordinaryError", "ordinaryFirst", "ordinaryLast"]:
            x[k] = np.zeros(24)
    return d, r


class DecisionsTest(unittest.TestCase):
    def test_parse(self):
        for lang in (("function", "printed slip"), ("함수", "전표")):
            a, b = lang
            self.assertEqual(
                p.parse([f'"Alma" = {b}', f'{a} ["Beto"]'], ["Alma", "Beto"]), -1
            )
            with self.assertRaises(ValueError):
                p.parse([f'"Alma" = {a}', f'"Beto" = {a}'], ["Alma", "Beto"])

    def test_color_tie(self):
        d, r = fake()
        for a in r:
            a["color"][:] = 0
        z = p.policy(d, r)
        self.assertFalse(z["gates"][..., 0].any())
        np.testing.assert_array_equal(z["votes"][..., 0], z["paths"][..., 1])
        self.assertTrue((z["votes"][..., 0, :, 7] == 1).all())
        self.assertTrue((z["votes"][..., 1, :, 7] == -1).all())
        r[0]["ordinaryFirst"][5] = 1
        with self.assertRaises(ValueError):
            p.policy(d, r)

    def test_ungated(self):
        d, r = fake()
        z = p.policy(d, r)
        self.assertTrue((z["paths"][..., 0] == z["paths"][..., 12]).all())
        r[1]["logits"][7, 0, 0, 0] += 1
        with self.assertRaises(ValueError):
            p.policy(d, r)
