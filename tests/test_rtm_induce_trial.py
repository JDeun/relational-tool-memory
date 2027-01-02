import random
import unittest

from rtm_induce_lang import program
from rtm_induce_net import init
from rtm_induce_tasks import World, error, inputs
from rtm_induce_trial import rollout


class TrialTests(unittest.TestCase):
    def test_rebuild(self):
        g = random.Random(92)

        def make(code):
            rows = inputs(g)
            y = tuple(program(code, row) for row in rows[:3])
            return World(code, rows, y, error(g, y))

        a, b = rollout(init(230), [make((0, 1, 2)), make((1, 11, 3))])
        for entry in (a, b):
            self.assertEqual(entry["replay"][:2], entry["replay"][2:])
            for d in entry["events"]:
                self.assertEqual(d["matched"]["check"], d["memory"]["check"])
                self.assertEqual(d["fixed"]["check"], d["solo"]["check"])
