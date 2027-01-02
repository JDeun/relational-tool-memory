"""Small synthetic examples only. No system timing required."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_cranse as cr


@unittest.skipIf(torch is None, "torch")
class Cranse(unittest.TestCase):
    @torch.no_grad() if torch is not None else (lambda f: f)
    def test_two_revisions(self):
        cfg, w, _ = cr.fixture(205)
        net = cr.Dory(cfg, w, cr.parallel)
        head = torch.linspace(-1.0, 1.0, 9, dtype=torch.float64)
        x = head.new_ones((2, 5, 8))
        table = head.new_tensor([[-1, 1, 1, -1], [-1, -1, 1, 1]])
        logits = head.new_tensor([[0.0, 0.0], [1.0, -2.0]])
        data = x, logits, table
        saved = table.clone()
        ref = cr.references(net, head, [data])[0]
        for mode in cr.MODES:
            out = head.new_empty((7, 2))
            size = cr.series(net, head, data, mode, 2, out)
            self.assertGreater(size, 0)
            self.assertTrue(torch.equal(out[2:], out[:-2]))
            self.assertTrue(torch.equal(saved, table))
            self.assertTrue(
                torch.allclose(
                    out[:2], ref[:, int(mode == "direct")], rtol=0.0, atol=1e-9
                )
            )
            self.assertEqual(cr.digest(out), cr.digest([*out[:2], *out[2:]]))

    def test_percentile(self):
        row = {
            "batchNs": list(range(1, 25)),
            "warmNs": [1, 1],
            "totalNs": 320,
            "count": 2,
            "peak": 60,
            "startPeak": 50,
            "warmPeak": 59,
            "carryBytes": 3,
        }
        r = cr.stats(row)
        self.assertEqual(r["p95Ms"], 23 / 1e6)
        self.assertEqual(r["extra"], 10)
        with self.assertRaises(ValueError):
            cr.stats({**row, "totalNs": 100})

    def test_no_ties(self):
        x = [dict.fromkeys(cr.METRICS, 1)] * 3
        y = [dict.fromkeys(cr.METRICS, 2)] * 3
        self.assertTrue(cr.compare(y, x)["pass"])
        self.assertFalse(cr.compare(y, y[:1] + x[1:])["pass"])
        with self.assertRaises(ValueError):
            cr.compare(y, x[:1])
