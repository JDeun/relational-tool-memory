import math
import unittest

import rtm_repair_memodaydory_oarfish as m
import torch

b = m.b
D = m.D


class TestChanges(unittest.TestCase):
    def setUp(self):
        self.priors = torch.tensor([[1] * 8, [4, 0, 0, 0, 0, 0, 0, 4]], dtype=D) / 8

    def test_single_and_joint(self):
        log = b.Records(torch.tensor([[1, 2]]), torch.tensor([[1, 1]]))
        self.assertAlmostEqual(m.evidence(log, self.priors, "factor"), 0)
        self.assertAlmostEqual(
            m.evidence(log, self.priors, "filter"), math.log(16 / 25)
        )
        self.assertAlmostEqual(
            m.transition(0, log, self.priors, "cumulative"), math.log(16 / 25)
        )
        self.assertAlmostEqual(
            m.sigmoid(m.transition(0, log, self.priors, "filter")),
            1 / 8 + 0.75 * 16 / 41,
        )

    def test_forced_probe(self):
        q = torch.tensor([[0.0, 0.0], [0.7, 0.3], [0.6, -0.9]], dtype=D)
        p = self.priors[0]
        original = b.plans(q, p)["adaptive"]
        plan = m.force(q, p, original, 2)
        self.assertEqual(plan.first[:2].tolist(), [4, 4])
        self.assertEqual(plan.follow[0].tolist(), [0, 0])
        self.assertEqual(plan.first[-1], original.first[-1])
        self.assertTrue(torch.equal(plan.follow[-1], original.follow[-1]))

    def test_partial(self):
        skip = b.Records(
            torch.zeros(2, 2, dtype=torch.long), torch.zeros(2, 2, dtype=torch.long)
        )
        active = b.Records(
            torch.tensor([[0, 0], [4, 1]]), torch.tensor([[0, 0], [0, 1]])
        )
        ref = m.resume(self.priors, [skip, active, active])
        i, logs = m.toggle(ref)
        self.assertEqual(i, 1)
        self.assertEqual(logs[1].bit.tolist(), [[0, 0], [1, 1]])
        full = m.resume(self.priors, logs)
        short = m.resume(self.priors, logs, ref, i)
        self.assertEqual(full.odds, short.odds)
        self.assertTrue(torch.equal(torch.cat(full.post), torch.cat(short.post)))
        self.assertNotEqual(ref.odds[2], short.odds[2])
        self.assertTrue(torch.equal(logs[2].bit, ref.records[2].bit))

    def test_mini(self):
        with torch.no_grad():
            out = m.trial(
                m.schedule(9307301, 1)[0], 0.22, 0.68, size=5, tr=24, va=8, cal=16
            )
        self.assertEqual(sum(out["direct_differences"].values()), 0)
        self.assertEqual(out["trust"]["recent"], [1] * 9)
        self.assertEqual(out["trust"]["mix"], [0.5] * 9)
        for k, w in out["full"].items():
            self.assertEqual(
                w["hits"], out["early"][k]["hits"] + out["late"][k]["hits"]
            )
            self.assertEqual(w["net16"], 16 * w["hits"] - w["cost_units"])
