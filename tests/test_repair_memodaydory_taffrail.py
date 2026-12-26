"""TAFFRAIL. Handcrafted toy layers and fictitious trace counters only."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_taffrail as rail


class Toy:
    def __init__(self):
        self.lengths = []

    def layer(self, x, i):
        if i != 1:
            raise ValueError("Only token-local layer 1")
        self.lengths.append(x.size(1))
        return x + 0.5 * x.square()

    def terminal(self, h, pool):
        self.pool = pool
        return torch.bmm(pool, h)


def _row():
    return {
        "warmNs": [12, 12],
        "batchNs": [12] * 24,
        "totalNs": 300,
        "stageNs": [[1, 2, 3, 2, 2] for _ in range(26)],
        "stagePeaks": [[10, 11, 12, 14, 14], [14, 14, 15, 15, 15]]
        + [[15] * 5 for _ in range(24)],
        "startPeak": 10,
        "peak": 15,
    }


@unittest.skipIf(torch is None, "torch")
class Taffrail(unittest.TestCase):
    def test_schedule_and_strict_comparison(self):
        schedule = list(rail.order())
        self.assertEqual(len(set(schedule)), 18)
        for case in rail.CASES:
            order = [m for c, _, m in schedule if c == case]
            self.assertEqual(order[::3], list(rail.MODES))
            for i in range(3):
                self.assertEqual(set(order[i::3]), set(rail.MODES))
        with self.assertRaises(ValueError):
            rail.check({"runs": []})
        better = {
            "rows": [{"ms": 3, "peak": 9, "extra": 4} for _ in range(3)],
            "accurate": True,
        }
        base = {
            "rows": [{"ms": 4, "peak": 10, "extra": 5} for _ in range(3)],
            "accurate": True,
        }
        self.assertTrue(rail.compare(base, better)["pass"])
        better["rows"][0]["extra"] = 5
        self.assertFalse(rail.compare(base, better)["pass"])

    def test_warm_and_measured_peaks(self):
        row = _row()
        result = rail.stats(row)
        self.assertEqual(
            result["firstPeak"], {"phase": "warmup", "batch": 2, "stage": "mlp"}
        )
        self.assertEqual(result["stageMs"]["mlp"], 72 / 1e6)
        self.assertEqual(result["postWarmIncrease"], 0)
        self.assertEqual(result["extra"], 5)
        self.assertTrue(result["beforeAttentionInBatch"])
        row["stagePeaks"][-1][-2:] = [19, 19]
        row["peak"] = 19
        result = rail.stats(row)
        self.assertEqual(
            result["firstPeak"],
            {"phase": "measured", "batch": 24, "stage": "attentionAndProjection"},
        )
        self.assertFalse(result["beforeAttentionInBatch"])
        self.assertEqual(result["postWarmIncrease"], 4)
        self.assertEqual(sum(result["observedPeakIncreases"].values()), 9)
        row["stagePeaks"][1][2] = 10
        with self.assertRaises(ValueError):
            rail.stats(row)

    def test_only_ready_or_end(self):
        row = _row()
        row["peak"] = 20
        result = rail.stats(row)
        self.assertEqual(result["firstPeak"]["phase"], "end")
        self.assertEqual(result["endIncrease"], 5)
        row["stagePeaks"] = [[20] * 5 for _ in range(26)]
        row["startPeak"] = 20
        result = rail.stats(row)
        self.assertEqual(result["firstPeak"]["phase"], "ready")
        self.assertEqual(result["extra"], 0)

    def test_stages_and_no_retained_pool(self):
        x = torch.arange(2 * 19 * 2, dtype=torch.float32).reshape(2, 19, 2) / 64
        params = [
            torch.zeros(2, 2, 4),
            torch.ones(2, 3),
            torch.tensor([1.0, -1.0, 2.0, 1.0]),
        ]
        expected = rail.bt.score(Toy(), "fold", x, params)
        for mode in rail.MODES:
            net = Toy()
            trace = []
            out = torch.empty(2)
            rail._path(net, mode, x, params, out, trace.append)
            self.assertFalse(hasattr(net, "pool"))
            self.assertEqual(trace, [0, 1, 2, 3, 4])
            self.assertEqual(net.lengths, [16, 3] if mode == "tiled" else [19])
            torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_iterative_bisection(self):
        g = torch.tensor([0.0, -17.0, -16.0, -0.25, -1.0], dtype=torch.float64).reshape(
            1, 5, 1
        )
        q = torch.ones((1, 5, 1, 1), dtype=g.dtype)
        v = torch.arange(5, dtype=g.dtype).reshape(1, 5, 1, 1, 1)
        args = q, q[:, :, None], v, g, 0.5 * q
        self.assertEqual([s.stop - s.start for s, _ in rail._plan(g)], [2, 3])
        ref = rail.pennant.adaptive(*args)
        for mode in ("adaptive", "tiled"):
            torch.testing.assert_close(rail._kernel(mode)(*args), ref, atol=0, rtol=0)
        with self.assertRaises(ValueError):
            rail._plan(-g)
