import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rtm_repair_memodaydory_auk as a
import torch


class ChannelRouting(unittest.TestCase):
    def test_one_observation(self):
        # Same signs half the time, opposite signs reveal the winner with 7/8.
        self.assertEqual(
            a.theory(1), {"tie": "1/2", "conflict": "11/16", "all": "27/32"}
        )

    def test_relation_order_tie_and_boundary(self):
        signs = torch.tensor([[[1, 1], [1, -1]], [[1, 1], [-1, 1]]], dtype=a.DT)
        outcomes = torch.tensor([[1, 1], [1, 1]], dtype=a.DT)
        r = a.relation(signs, outcomes)
        self.assertEqual(r.tolist(), [[1, 0], [0, 1]])
        other = torch.tensor([[0.0, 0.0], [-0.25, 0.25]], dtype=a.DT)
        self.assertEqual(a.strong(other).tolist(), [0, 1])
        self.assertTrue(torch.equal(a.channel_rule(other), a.SIGNS.T))
        self.assertEqual(a.labels(torch.tensor([-0.1, 0, 0.1])).tolist(), [-1, 1, 1])

    def test_ridge_intercept_and_cross_terms(self):
        x = torch.tensor([[[1.0], [3.0]]], dtype=a.DT)
        y = torch.tensor([[1.0, 3.0]], dtype=a.DT)
        head = a.fit(x, y)
        self.assertAlmostEqual(float(head.bias), 2 / 3)
        self.assertAlmostEqual(float(head.slope.item()), 2 / 3)
        crossed = a.interactions(x[None], torch.tensor([[1, -2]], dtype=a.DT))
        self.assertEqual(crossed[0, 0, 1].tolist(), [3, 1, -2, 3, -6])

    def test_ties_and_validation_grouping(self):
        target = a.SIGNS[:, 0].repeat(6, 1)
        signal = target[None, ..., None].repeat(2, 1, 1, 1)
        z = torch.zeros_like(signal)
        x = {0: z, 2: z.clone(), 4: z.clone()}
        x[2][0, :3] = signal[0, :3]
        x[4][0, 3:] = signal[0, 3:]
        groups = torch.arange(6) // 3
        counts, route = a.choose(x, target, groups)
        self.assertEqual(counts[0].tolist(), [[6, 12, 6], [6, 6, 12]])
        self.assertEqual(route.tolist(), [[2, 4], [0, 0]])
        routed = a.route_scores({h: v[..., 0] for h, v in x.items()}, route[:, groups])
        self.assertTrue(torch.equal(routed[0], target))
        self.assertEqual(int(routed[1].count_nonzero()), 0)

    def test_one_write_and_no_injected_next_answer(self):
        embeds = torch.arange(32, dtype=a.DT)[:, None].repeat(1, 8)
        net = SimpleNamespace(w={"model.embed_tokens.weight": embeds})
        stack = SimpleNamespace(
            ctx=SimpleNamespace(net=net), nets=[net] * 3, prev=[None] * 3
        )
        seen = []

        def emit(net, h, x, u, q, state, count, delta, kind):
            if delta is not None:
                seen.append((h, delta, kind))
            return x

        def project(net, prev, x, count):
            return SimpleNamespace(state=None), None, None

        record = torch.tensor([[0.25, -0.5], [-1, 1]], dtype=a.DT)
        with (
            patch.object(a.t, "expand", return_value=None),
            patch.object(a.g, "emit", side_effect=emit),
            patch.object(a.g, "project", side_effect=project),
        ):
            result = a.read(stack, record, 0)
        self.assertEqual(result.shape, (2, 2, 4, 8))
        self.assertEqual(result[0, 0, :, 0].tolist(), [8, 9, 10, 11])
        self.assertTrue(bool((result[1] == 3).all()))
        self.assertEqual(len(seen), 1)
        layer, delta, kind = seen[0]
        self.assertEqual((layer, kind), (0, "matrix"))
        self.assertTrue(torch.equal(delta[:, 0], record.repeat_interleave(4, dim=0)))
        self.assertEqual(int(delta[:, 1:].count_nonzero()), 0)

    def test_one_tool_removes_both_horizons(self):
        answer = a.SIGNS.T
        # Channel A always wins for the selected model, B for the control.
        selected = answer[0].expand(2, 2, 4)
        control = answer[1].expand(2, 2, 4)
        output = a.evaluate_answers({"selected": selected, "fixed": control}, answer)
        self.assertEqual(output["conflict"]["both"]["hits"], 2)
        self.assertEqual(output["agree"]["pooled"]["hits"], 8)
        self.assertEqual(
            output["all"]["pooled"]["controls"]["fixed"],
            {
                "hits": 12,
                "fixed_by_selected": 4,
                "lost_by_selected": 4,
                "min_leaving_one_tool_out": -4,
            },
        )

    def test_mock_tools_and_all_readouts(self):
        # A/B histories are opposed at every step. Both tools follow the
        # matching channel, except both suffer one erroneous report.
        signals = torch.tensor([[[1, 0]] * 8] * 2)
        with patch.object(
            torch,
            "randint",
            side_effect=[
                torch.tensor([0, 1]),
                signals,
                torch.tensor([[0] + [1] * 7] * 2),
            ],
        ):
            r, y = a.tools(None, 2)
        self.assertEqual(r.tolist(), [[0.75, -0.75], [-0.75, 0.75]])
        self.assertTrue(torch.equal(y, a.SIGNS.T))

        def fake_read(stack, record, site=None, direct=False):
            clean = a.SIGNS.expand(2, len(record), 4, 2)
            if site is None:
                return clean
            return clean * record[None, :, None, :]

        with patch.object(a, "read", side_effect=fake_read):
            model = a.train(None, r.repeat(3, 1), y.repeat(3, 1))
            pred, selected, err = a.predict(None, r, model)
        self.assertEqual(len(pred), 10)
        self.assertTrue(torch.equal(pred["channel"], y.expand(2, -1, -1)))
        self.assertEqual(int(selected.count_nonzero()), 0)
        self.assertEqual(max(err.values()), 0.0)
