"""Hand checks for FAIRLEAD. No generated scenes or validation labels."""

import unittest
from types import SimpleNamespace

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_fairlead as f


class Identity:
    def layer(self, x, j):
        if j != 0:
            raise ValueError(j)
        return x


@unittest.skipIf(torch is None, "torch")
class Fairlead(unittest.TestCase):
    def setUp(self):
        self.hard = torch.tensor(
            [[1, 1], [0, 1], [1, -1], [-1, -1]], dtype=torch.float64
        )
        self.prior = self.hard.new_tensor([[[-1, 1, 1, -1], [-1, -1, 1, 1]]]).repeat(
            4, 1, 1
        )
        self.seen = self.prior.clone()
        self.seen[:, 0, 3] = 1

    def test_strict_11(self):
        t = f.apply(self.hard, self.prior, self.seen)
        self.assertEqual(t[:, 0, 3].tolist(), [1, -1, -1, -1])
        self.assertTrue(torch.equal(t[:, 1], self.prior[:, 1]))
        self.assertTrue(torch.all(self.seen[:, 0, 3] == 1))
        self.seen[0, 1, 0] *= -1
        with self.assertRaises(ArithmeticError):
            f.apply(self.hard, self.prior, self.seen)

    def test_training_labels_ignore_gate(self):
        x, y, _ = f.cw.record(f.cw.br.XOR, True, 0)
        u, v, _ = f.cw.record(f.cw.br.A, False, 1)
        e = f.cw.Evidence(((x, u),), ((y, v),), None)
        t = SimpleNamespace(tools=torch.tensor([0]), forced=self.hard[:1])
        writes, labels = f.training_tables(t, e, self.hard[1:2])
        self.assertTrue(torch.equal(writes[0], writes[1]))
        self.assertEqual(labels.tolist(), [[-1, 1], [1, 1]])

    def test_entry_errors_are_not_prediction_changes(self):
        v = SimpleNamespace(
            forced=self.hard[[1, 0, 2, 3]],
            correction=torch.tensor([1, 0, 2, 3]),
            gap=torch.tensor([3, 4, 1, 2]),
        )
        before = torch.ones_like(self.hard)
        out = f.diagnostics(v, self.hard, self.prior, self.seen, before, before)
        self.assertEqual(out["all"]["falsePositive"], 1)
        self.assertEqual(out["all"]["falseNegative"], 1)
        self.assertEqual(out["all"]["requiredMissed"], 1)
        self.assertEqual(out["all"]["wrongTransition"], 1)
        self.assertEqual(out["all"]["unwanted"], 0)
        after = before.clone()
        after[0, 0] = -1
        out = f.diagnostics(v, self.hard, self.prior, self.seen, before, after)
        self.assertEqual(out["ordinary"]["unwanted"], 1)
        self.assertEqual(out["all"]["wrongTransition"], 2)
        after[2, 0] = -1
        with self.assertRaises(ArithmeticError):
            f.diagnostics(v, self.hard, self.prior, self.seen, before, after)

    def test_strict_reductions_and_weak_preservation(self):
        row = {
            "unwanted": 1,
            "lost": 1,
            "movedRequired": 2,
            "newHits": 5,
            "lostRequired": 0,
            "fixedRequired": 2,
        }
        base = dict(row, unwanted=2, lost=2)
        changes = {"all": {"internal": row, "ungated": base}}
        self.assertTrue(f.criteria(changes)["pass"])
        for key, n in (
            ("newHits", 4),
            ("movedRequired", 1),
            ("unwanted", 2),
            ("lost", 2),
        ):
            changes["all"]["internal"] = dict(row, **{key: n})
            self.assertFalse(f.criteria(changes)["pass"])

    def test_closed_update_and_direct_controls(self):
        x = self.hard.new_zeros((4, 2, 8))
        model = Identity()
        head = self.hard.new_zeros(9)
        head[-1] = 1
        w = dict.fromkeys(
            ("internal", "pre", "output", "clean", "ungated", "soft"), head
        )
        _, _, z, err = f.endpoint(
            model, model, x, self.hard, self.hard / 2, self.prior, self.seen, w
        )
        self.assertEqual(err, 0)
        self.assertTrue(torch.equal(z["binary"], z["ungatedBinary"]))
        self.assertTrue((z["internal"][1:, 0] < 0).all())
        self.assertTrue((z["ungated"][:, 0] > 0).all())
        self.assertTrue((z["ungatedProduct"][1:, 0] > z["product"][1:, 0]).all())

    def test_single_history_restore(self):
        x, y, _ = f.cw.record(f.cw.br.XOR, True, 0)
        u, v, _ = f.cw.record(f.cw.br.A, False, 1)
        e = f.cw.Evidence(((x, u),) * 8, ((y, v),) * 8, None)
        scene = SimpleNamespace(x=self.hard.new_zeros((8, 2, 8)), tools=torch.arange(8))
        hard = self.hard.repeat(2, 1)
        model = Identity()
        head = self.hard.new_zeros(9)
        head[-1] = 1
        w = dict.fromkeys(
            ("internal", "pre", "output", "clean", "ungated", "soft"), head
        )
        a, b = f.cw.infer(e.original), f.cw.infer(e.measured)
        old, new = (
            f.endpoint(model, model, scene.x, hard, hard, a, t, w) for t in (a, b)
        )
        record = f.replay(model, scene, e, hard, head, old, new)
        self.assertEqual(len(record), 16)
        self.assertEqual(sum(i["stored"] for i in record.values()), 8)
        self.assertEqual(sum(i["writes"] for i in record.values()), 2)
        self.assertEqual(sum(i["states"] for i in record.values()), 2)
