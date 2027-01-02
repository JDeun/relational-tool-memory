import json
import random
import unittest
from copy import deepcopy

from rtm_induce_lang import program
from rtm_induce_net import init
from rtm_induce_score import audit, delta
from rtm_induce_tasks import World, error, inputs
from rtm_induce_trial import freeze, rollout


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gen = random.Random(19)
        rows = inputs(gen)
        code = (5, 7, 11)
        past = tuple(program(code, v) for v in rows[:3])
        cls.w = World(code, rows, past, error(gen, past))
        cls.log = json.loads(freeze(rollout(init(135), [cls.w])))[0]

    def test_consistency(self):
        b, records = audit(self.w, self.log)
        self.assertLessEqual(b["before"], b["after"])
        self.assertEqual(len(records), 2)
        self.assertEqual(records[1]["direct"]["covered"], records[1]["late"]["covered"])

    def test_trace_rejected(self):
        for change in ("probe", "attempt", "prediction", "budget", "replay"):
            v = deepcopy(self.log)
            event = v["events"][0]["reset"]
            if change == "probe":
                event["check"][0] = 8
            if change == "attempt":
                event["attempts"][1] = event["attempts"][0]
            if change == "prediction":
                event["after"][1].append(4096)
            if change == "budget":
                event["cuts"][3] += 1
            if change == "replay":
                v["replay"][0] = "broken"
            with self.assertRaises(AssertionError):
                audit(self.w, v)

    def test_margin(self):
        self.assertEqual(
            delta([1, 0, 1], [0, 1, 0]), {"gain": 2, "loss": 1, "net": 1, "worst": 0}
        )
