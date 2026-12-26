"""Hand-constructed controls for JACKSTAY. No registered draws."""

import unittest
from types import SimpleNamespace

import rtm_repair_memodaydory_jackstay as j
import torch


def tensor(x):
    return torch.tensor(x, dtype=torch.float64)


class TestJackstay(unittest.TestCase):
    def test_same_marginals_do_not_determine_xor(self):
        joint = tensor([[0.45, 0.05, 0.05, 0.45]])
        product = j.law.independent(joint)
        table = tensor([[[-1, 1, 1, -1], [-1, 1, 1, 1]]])
        self.assertEqual(product.tolist(), [[0.25] * 4])
        torch.testing.assert_close(j.direct(joint, table), tensor([[-0.8, 0.1]]))
        torch.testing.assert_close(j.direct(product, table), tensor([[0, 0.5]]))

    def test_event_score_averaged_once(self):
        signs = tensor([[1, 1], [-1, 1]])
        p = tensor([[0.5, 0, 0, 0.5], [0, 1, 0, 0]])
        r = j.calibration(j.law.Estimate(-signs, signs, p, j.law.independent(p)), signs)
        self.assertEqual((r["n"], r["positive"], r["bothWrong"]), (2, 1, 2))
        self.assertEqual(r["joint"], 0.25)
        self.assertEqual(r["product"], 0.5625)

    def test_correction_penalties_are_separate(self):
        old = tensor([1, 1, 1, -1])
        new = tensor([-1, -1, 1, -1])
        before = tensor([1, -1, -1, -1])
        after = tensor([-1, -1, 1, 1])
        row = j.cw.bo.change(
            before, after, old, new, torch.ones_like(old, dtype=torch.bool)
        )
        self.assertEqual(j.losses(row), {"missed": 1, "cost1": 4, "cost4": 7})
        self.assertEqual((row["newHits"], row["fixed"], row["lost"]), (3, 2, 1))
        with self.assertRaises(ArithmeticError):
            j.losses(dict(row, lost=2))

    def test_crossings(self):
        left = torch.tensor([1, 1, 0, 0, 0], dtype=torch.bool)
        right = torch.tensor([1, 0, 0, 1, 1], dtype=torch.bool)
        self.assertEqual(
            j.contrast(left, right), {"both": 1, "neither": 1, "fixed": 2, "lost": 1}
        )
        with self.assertRaises(ValueError):
            j.contrast(left, right[:-1])

    def test_full_replay(self):
        # No simulated evaluation data. Eight rows, one per history.
        cfg, w, _ = j.cw.fixture(115)
        model = j.cw.Dory(cfg, w, j.cw.recurrent)
        triangle = j.cw.Dory(cfg, w, j.cw.parallel)
        tools = torch.arange(8)
        x = tensor([0.1, -0.3, 0.2, 0.1, 0.4, 0.6, -0.5, 0.1]).repeat(8, 20, 1)
        v = SimpleNamespace(
            x=x, tools=tools, role=torch.stack((tools % 2, 1 - tools % 2), 1)
        )
        e = j.cw.evidence(v)
        q = tensor([[0.4, 0.1, 0.1, 0.4]]).repeat(8, 1)
        logits = tensor([[1.0, -1.0]]).repeat(8, 1)
        a = j.law.Estimate(logits, logits, q, j.law.independent(q))
        _, design = j.representations(model, x, a, j.cw.infer(e.original))
        heads = {k: torch.arange(1.0, 10.0, dtype=x.dtype) for k in design}
        initial, final = [
            j.predict(model, triangle, x, a, j.cw.infer(h), heads)
            for h in (e.original, e.measured)
        ]
        result = j.replay(model, v, e, q, heads["internal"], initial[0], final[0])
        self.assertEqual(len(result), 16)
        for key in ("writes", "states", "tables"):
            self.assertEqual(sum(item[key] for item in result.values()), 8)
        self.assertEqual(len(initial[1]), 16)
        self.assertTrue(torch.equal(initial[1]["removed"], final[1]["removed"]))


if __name__ == "__main__":
    unittest.main()
