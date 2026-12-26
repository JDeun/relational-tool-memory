"""Hand inputs for COAMING. No timed trials or registered synthetic inputs."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_coaming as co
    from rtm_repair_memodaydory_model import Dory, recurrent
    from rtm_repair_memodaydory_wake import fixture


@unittest.skipIf(torch is None, "requires torch")
class Coaming(unittest.TestCase):
    def test_revisions_and_live_payload(self):
        cfg, weights, _ = fixture(310, rows=1, length=1)
        net = Dory(cfg, weights)
        head = torch.arange(-4, 5, dtype=torch.float64) / 3
        batch = (
            torch.arange(-32, 32, dtype=torch.float64).reshape(2, 4, 8) / 9,
            torch.tensor([[0.25, -0.25], [1.5, 0.0]], dtype=torch.float64),
            torch.tensor([[1, 1, -1, -1], [-1, 1, -1, 1]], dtype=torch.float64),
        )
        untouched = [t.clone() for t in batch]
        states = co._states(Dory(cfg, weights, recurrent), batch)
        scores = co.base.references(net, head, [batch])[0]
        initial = {
            "full": 4 * 8 + 8,
            "cache": 8 + 3 * 48 + 4 * 3 * 2,
            "eager": 4 + 2 * 9,
            "lazy": 8 + 3 * 48 + 4 * 3 * 2 + 9,
            "direct": 8,
            "directEager": 4 + 2,
            "directLazy": 8 + 1,
        }
        for count in (0, 1):
            for mode, first in initial.items():
                out = torch.empty((1 + 3 * count, 2), dtype=torch.float64)
                sizes, _, _ = co._replay(
                    net, head, batch, mode, count, out, states, scores
                )
                final = first
                if count and mode == "lazy":
                    final = initial["eager"]
                elif count and mode == "directLazy":
                    final = initial["directEager"]
                self.assertEqual(
                    sizes, (16 * first, 16 * final, 16 * max(first, final))
                )
                for actual, original in zip(batch, untouched, strict=True):
                    self.assertTrue(torch.equal(actual, original))

    def test_order_and_strict_metrics(self):
        jobs = list(co.order())
        self.assertEqual(len(set(jobs)), 63)
        self.assertEqual(
            [mode for _, _, mode in jobs[:21:7]], ["full", "eager", "direct"]
        )
        rows = {m: {"rows": [dict.fromkeys(co.base.METRICS, 2)] * 3} for m in co.MODES}
        rows["lazy"]["rows"] = [dict.fromkeys(co.base.METRICS, 1) for _ in range(3)]
        rows["lazy"]["rows"][1]["extra"] = 2
        decision = co._comparisons(rows)["lazyVsCache"]
        self.assertTrue(decision["timePass"])
        self.assertFalse(decision["pass"])
        rows["lazy"]["rows"][2]["p95Ms"] = 2
        self.assertFalse(co._comparisons(rows)["lazyVsCache"]["timePass"])

    def test_reject_sign_and_nonfinite(self):
        for value in (1e-12, float("nan")):
            with self.assertRaises(ArithmeticError):
                co._error(torch.tensor([value]), torch.zeros(1), signs=True)
        with self.assertRaises(ValueError):
            co.check({"rows": []})
