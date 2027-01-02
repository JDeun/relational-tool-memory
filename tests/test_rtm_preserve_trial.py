import json
import unittest

from rtm_preserve_trial import run_world
from test_rtm_preserve_layer import example


class TrialTest(unittest.TestCase):
    def test_trace(self):
        model = example()
        a = run_world(model, 9, "noisy", 1)
        b = run_world(model, 9, "noisy", 2)
        self.assertEqual(a["history"], b["history"])
        self.assertEqual(len(json.loads(json.dumps(a))["events"]), 4)
        for x, y in zip(a["events"], b["events"], strict=True):
            self.assertEqual(x["anchor"], y["anchor"])
            self.assertEqual(len(x["observation"]["calls"]), 1)
        for t in b["tracks"].values():
            w = t["waves"]
            self.assertEqual(len(w), 4)
            self.assertEqual(w[0]["journal"][3], w[1]["journal"][0])
            for r in w:
                j = r["journal"]
                self.assertEqual(j[0], j[4])
                self.assertEqual(j[3], j[5])
                self.assertEqual(r["predictions"]["kernel"], j[3][1])
