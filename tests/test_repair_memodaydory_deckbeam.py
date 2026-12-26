import unittest

import rtm_repair_memodaydory_deckbeam as b
import torch


class DeckbeamTests(unittest.TestCase):
    def test_schedule(self):
        rows = list(b.schedule())
        self.assertEqual(len(rows), 54)
        self.assertEqual(len(set(rows)), 54)
        self.assertEqual(len({rows[i][1] for i in (0, 18, 36)}), 3)
        for scope in b.read.SCOPES:
            starts = [r[2] for r in rows[::6] if r[1] == scope]
            self.assertEqual(len(set(starts)), 3)

    def test_summary(self):
        x = b.metrics(350, list(range(24, 0, -1)), [12, 13, 16])
        self.assertEqual((x["medianNs"], x["p95Ns"], x["addedBytes"]), (12.5, 23, 4))
        with self.assertRaises(ArithmeticError):
            b.metrics(350, list(range(24, 0, -1)), [12, 13, 11])

    def test_hash(self):
        x = torch.ones(2, 3, dtype=torch.bool)
        self.assertNotEqual(b.decisions_hash(x), b.decisions_hash(x.T))
        self.assertNotEqual(b.decisions_hash(x), b.decisions_hash(~x))

    def test_input_groups(self):
        orig, measured, _ = b.cw.record(b.cw.br.XOR, True, 1)
        e = b.cw.Evidence(((orig, orig),) * 8, ((measured, measured),) * 8, None)
        s = b.pairs(e)
        self.assertEqual(set(s), {"events", "refs"})
        self.assertEqual(s["events"].shape, (8, 2, 4, 256, 2))
        flip = b.read.orientation(s["refs"])
        for n, reference in [(3, e.original), (4, e.measured)]:
            self.assertTrue(
                torch.equal(
                    b.read.observe(s["events"][:, :, :n], flip), b.cw.infer(reference)
                )
            )

    def test_fixes_and_losses(self):
        old = torch.tensor([[0, 1], [1, 1]])
        new = torch.tensor([[1, 1], [1, 0]])
        x = b.correctness(old, new, torch.ones_like(old, dtype=torch.bool))
        self.assertEqual(
            (x["before"], x["pairedAfter"], x["fixed"], x["lost"]), (3, 1, 1, 1)
        )

    def test_one_changed_mode_per_tool_without_targets(self):
        torch.set_num_threads(1)
        cfg, w, _ = b.cw.fixture(22447)
        net = b.cw.Dory(cfg, w, b.cw.recurrent)
        records = [
            b.cw.record(table, change, 0)
            for table, change in ((b.cw.br.XOR, True), (b.cw.br.B, False))
        ]
        orig, measured, _ = zip(*records, strict=True)
        e = b.cw.Evidence((orig,) * 8, (measured,) * 8, None)
        x = torch.arange(4 * 20 * 8, dtype=torch.float64).reshape(4, 20, 8) / 200
        data = {
            "x": x,
            "tools": torch.arange(4),
            "history": torch.zeros(8, 4, 2, dtype=torch.bool),
            **b.pairs(e),
        }
        theta = x.new_zeros(113)
        tables = x.new_ones(2, 4, 4)
        ws = torch.linspace(-0.1, 0.1, 49, dtype=x.dtype)
        a = x.new_tensor([0.5, 1.0, 0.25, 0.0])
        c = {
            "theta": theta,
            "table": tables,
            "internal": ws,
            "internalAlpha": a,
            "mlpDirect": ws,
            "mlpDirectAlpha": a,
            "bound": b.read.hw.bound(net, ws),
        }
        baseline = {"mass": x.new_full((4, 4), 0.25)}
        paths = b.law.g._paths()
        from types import SimpleNamespace

        labels = [b.cw.infer(h) for h in (e.original, e.measured)]
        ref = [
            b.reference(
                net, c, SimpleNamespace(x=x), baseline["mass"], t[data["tools"]]
            )
            for t in labels
        ]
        for mode in b.read.MODES:
            out, record = b.verify_batch(
                net, c, paths, data, mode, "cycle", baseline, ref, labels
            )
            self.assertTrue(torch.equal(out[:2], out[2:]))
            self.assertEqual(record["revisionBytes"], 1040)
