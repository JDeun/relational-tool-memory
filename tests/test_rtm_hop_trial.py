import unittest

import numpy as np
from rtm_hop_trial import one, pick, transform
from test_rtm_hop_features import embed, record


class Replay(unittest.TestCase):
    def test_fit_and_restore(self):
        events = [record(), record()]
        cases = [[(record(), (i + j) % 3, str(i)) for j in range(2)] for i in range(5)]
        a = one("06", embed, cases, events, 0)
        self.assertTrue(a["restored"])
        self.assertLess(a["outside_max"], 1e-8)
        self.assertEqual(
            a["choices"]["normal"]["removed"], a["choices"]["bad"]["removed"]
        )
        for k in ("normal", "bad", "masked", "hidden", "reordered"):
            self.assertEqual(len(a["choices"][k]["inside"]), 2)

    def test_no_mutation(self):
        events = [record()]
        masked = transform(events, "masked")
        self.assertTrue(all(not k["name"] for k in masked[0]["options"]))
        self.assertEqual(transform(events, "hidden")[0]["observed"], "")
        self.assertEqual(events, [record()])
        self.assertEqual(pick(np.array([[0.1, 0.1 + 1.0e-10]])).tolist(), [0])
