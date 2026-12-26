"""Hand-set checks of scoring, pairing and the primary gate."""

import unittest
from types import SimpleNamespace

import rtm_repair_memodaydory_grommet as g
import torch


def toy():
    tools = torch.arange(8).repeat_interleave(2)
    rows = torch.arange(len(tools))
    x = torch.sin(torch.arange(16 * 20 * 8, dtype=torch.float64) / 229).reshape(
        16, 20, 8
    )
    v = SimpleNamespace(
        x=x,
        tools=tools,
        order=rows % 2,
        role=torch.stack((tools % 2, 1 - tools % 2), 1),
        correction=tools % 2,
        forced=torch.stack(
            (2 * (tools % 2) - 1, 2 * ((tools // 2) % 2) - 1), 1
        ).double(),
        gap=1 + tools % 2,
    )
    logits = torch.stack((rows / 25.0 - 0.3, 0.4 - rows / 23.0), 1).double()
    mass = torch.tensor([[0.4, 0.1, 0.2, 0.3]], dtype=torch.float64).repeat(
        len(tools), 1
    )
    estimate = g.read.law.Estimate(logits, logits, mass, g.read.law.independent(mass))
    return v, estimate


class GrommetTest(unittest.TestCase):
    def test_end_to_end_control(self):
        v, a = toy()
        cfg, w, _ = g.cw.fixture(124)
        net = g.cw.Dory(cfg, w, g.cw.recurrent)
        prefix = g.read.prepare(net, v)
        heads = g.read.heads(net, {"x": v}, {"x": prefix}, {"x": a})
        run = g.read.run(net, v, prefix, a, heads)
        summary, compact, _, _ = g.score(v, run)
        self.assertEqual(summary["segments"]["forced"]["internal"]["rows"], 0)
        self.assertEqual(summary["transitions"]["internal"]["required"], 4)
        self.assertEqual(summary["moved"]["scope"], 32)
        self.assertEqual(compact["minima"]["triangle"], [0, 0])
        self.assertFalse(compact["strictPass"])
        self.assertEqual(
            summary["measures"]["internal"], summary["measures"]["triangle"]
        )

    def test_matched_ordinary(self):
        v, _ = toy()
        scenes = {group: dict.fromkeys(g.law.PANELS, v) for group in g.GROUPS}
        labels = {
            g.key(group, p, n): v.forced
            for group in g.GROUPS
            for p in g.law.PANELS
            for n in g.law.PREFIXES
        }
        paired = {k: {"internal": y > 0} for k, y in labels.items()}
        result = g.crosses(scenes, paired, labels)
        self.assertEqual(len(result), 52)
        self.assertTrue(
            all(x["internal"]["answers"]["fixed"] == 0 for x in result.values())
        )
        labels[g.key("ordinary", "longShared", 4)] = -v.forced
        with self.assertRaises(ArithmeticError):
            g.crosses(scenes, paired, labels)

    def test_two_endpoints_required(self):
        self.assertFalse(g.higher({"hits": 3, "pairs": 1}, {"hits": 2, "pairs": 1}))
        self.assertTrue(g.higher({"hits": 3, "pairs": 1}, {"hits": 2, "pairs": 0}))

    def test_direction(self):
        a = torch.tensor([[True, False], [True, True]])
        b = torch.ones_like(a)
        stats = g.contrasts(a, b)
        self.assertEqual(stats["answers"]["fixed"], 1)
        self.assertEqual(stats["pairs"]["fixed"], 1)
        self.assertEqual(stats["answers"]["lost"], 0)
