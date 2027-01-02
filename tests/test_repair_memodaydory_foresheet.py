import unittest

import rtm_repair_memodaydory_foresheet as f
import torch


class TestForesheet(unittest.TestCase):
    def setUp(self):
        self.low = torch.tensor([[1.0, 0, 0, 0, 0, 0]], dtype=torch.double)
        self.high = torch.tensor([[0.0, 0, 0, 0, 1, 0]], dtype=torch.double)

    def test_rates(self):
        a = f.rates()
        b = f.rates(flip=True)
        self.assertEqual(a.dtype, torch.double)
        self.assertEqual(a[:, 0].tolist(), [0.125, 0.125, 0.5, 0.5, 0.875, 0.875])
        self.assertEqual(a[:, 1].tolist(), [0.125, 0.375] * 3)
        self.assertTrue(torch.equal(a[:, 0], b[:, 0]))
        self.assertTrue(torch.equal(a[:, 1] + b[:, 1], torch.ones_like(a[:, 0])))

    def test_tolerance(self):
        scores = torch.tensor(
            [[0, 1, 1 + 1e-13], [1, 0, 1 + 2e-12]], dtype=torch.double
        )
        self.assertEqual(f._best(scores).tolist(), [1, 2])

    def test_stop(self):
        pol = f.plan(self.low, "F")
        self.assertEqual(pol.actions.tolist(), [[0] * 5])
        self.assertEqual(pol.answers.tolist(), [[0] * 21])
        self.assertEqual(
            f.expect(pol, self.low, "F").tolist(), [[7 / 8, 7 / 8, 0, 7 / 8]]
        )
        self.assertEqual(
            f.expect(pol, self.high, "F").tolist(), [[1 / 8, 1 / 8, 0, 1 / 8]]
        )

    def test_paired(self):
        pol = f.plan(self.low, "joint")
        self.assertEqual(pol.answers[0, 0].item(), 0)
        for flip, hit, both in ((False, 53 / 64, 49 / 64), (True, 35 / 64, 7 / 64)):
            val = f.expect(pol, self.low, "joint", flip)
            self.assertEqual(val.tolist(), [[hit, both, 0, (hit + both) / 2]])

    def test_no_information(self):
        w = torch.tensor([[0.0, 0, 0, 1.0, 0, 0]], dtype=torch.double)
        for kind in f.KINDS:
            pol = f.plan(w, kind)
            self.assertEqual(pol.actions.tolist(), [[0] * 5])
            self.assertEqual(pol.answers.tolist(), [[0] * 21])

    def test_independent_probes(self):
        pol = f.Policy(
            torch.zeros(1, 21, dtype=torch.long), torch.tensor([[1, 0, 0, 0, 0]])
        )
        pol.answers[0, 2] = 1
        self.assertEqual(
            f.expect(pol, self.high, "F").tolist(), [[91 / 128, 91 / 128, 1, 90 / 128]]
        )

    def test_index(self):
        actions = torch.tensor([[0, 0, 0, 0, 0], [2, 0, 0, 0, 1]])
        answers = torch.zeros(2, 21, dtype=torch.long)
        answers[1, 18] = 3
        answers[1, 3] = 2
        p = f.Policy(answers, actions)
        index = torch.tensor([1, 0, 1])
        probes = torch.full((3, 2, 2), -100)
        probes[0, 0, 1] = 1
        probes[0, 1, 0] = 1
        probes[2, 0, 1] = 0
        self.assertEqual(
            f.apply(p, index, probes).tolist(), [[3, 2, 1], [0, 0, 0], [2, 2, 0]]
        )

    def test_hand_batch(self):
        cases = [(1, 0, 0, 0, 2, 1), (1, 2, 0, 1, 0, 0)]
        for kind in f.KINDS:
            report = f.verify(cases, kind)
            self.assertEqual(report["traces"], 8)
            self.assertLessEqual(max(report["maxError"]), 1e-12)


if __name__ == "__main__":
    unittest.main()
