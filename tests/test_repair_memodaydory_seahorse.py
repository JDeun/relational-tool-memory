import unittest

import rtm_repair_memodaydory_seahorse as s
import torch


class Boundary(unittest.TestCase):
    def test_seed(self):
        with self.assertRaises(ValueError):
            s.audit([2309801, 2309801])
        rows = s.audit([2309805])[0]["environments"]
        self.assertNotIn("feedback", rows[-1])
        with self.assertRaises(ValueError):
            s.clean(rows[:1])

    def test_rounding(self):
        x = torch.ones(1, dtype=s.DT)
        self.assertEqual(float(s.difference(x + 1 / 4096, x, torch.float16)), 0)
        self.assertGreater(float(s.difference(x + 1 / 4096, x, s.DT)), 0)

    def test_signs(self):
        u = torch.tensor([[1.0, -1.0], [1.0, -1.0]], dtype=s.DT)
        scores = {
            "scalar": u,
            "gate": torch.tensor([[0.001, 0.02], [0.3, 0.4]], dtype=s.DT),
            "other": torch.tensor([[0.0, 0.0], [-1.0, -1.0]], dtype=s.DT),
        }
        rep, bins = s.grade(scores, s.a.Example(None, None, u))
        v = rep["other"]
        self.assertEqual((v["lost_sign"], v["reversed"], v["pair_changed"]), (2, 1, 2))
        self.assertEqual(sum(bins.values()), 4)

    def test_equivalence(self):
        s.o.t.setup()
        stack = s.o.t.make(4005011)
        reader, _ = s.y.read_vector(stack)
        d = s.m.examples({"wire": 4005012, "past": 4005013, "test": 4005014}, 4)
        theta = torch.ones(2, dtype=s.DT)
        z = s.forward(stack, theta, reader, d)
        r = s.y.branch(stack, reader, theta, d.mu, d.questions, "native")[0]
        self.assertTrue(torch.equal(r, z["late_fp64"]))
        self.assertTrue(torch.equal(torch.sign(r), torch.sign(z["early_fp64"])))
