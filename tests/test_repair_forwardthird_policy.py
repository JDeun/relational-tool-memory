import unittest

import numpy as np
import rtm_repair_forwardthird_policy as p
from rtm_repair_forward_replay import _answers


class Pair(unittest.TestCase):
    def test_exact(self):
        x = p.policy()
        np.testing.assert_array_equal(*x["two"])
        self.assertEqual(p.two(*p.PAIRS[0]), p.two(*p.PAIRS[1]))
        self.assertNotEqual(
            p.two(*p.PAIRS[0]), p.two(p.F(13, 20), p.F(19, 20), p.F(1, 2))
        )
        self.assertGreater(x["rates"][0, 0], x["rates"][0, 1])
        np.testing.assert_allclose(x["rates"][1], 19 / 200, atol=1e-12)

    def test_probe(self):
        d = p.io.load(p.src.DEST, p.PINS[7369])
        x = p.tools.second(d)
        d.pop("truth")
        d["ticket"][:, 1:] = ""
        z = p.inspect(d, x)
        used = set(d["ticket"][:, 0]) | set(d["probes"].flat) | set(x["second"])
        self.assertFalse(used.intersection(z["third"]))
        for s, t in enumerate(z["third"]):
            np.testing.assert_array_equal(z["thirdResponse"][s], _answers(s // 2, t))
        x["response"] = x["response"][:, ::-1]
        np.testing.assert_array_equal(p.inspect(d, x)["same"], ~z["same"])
