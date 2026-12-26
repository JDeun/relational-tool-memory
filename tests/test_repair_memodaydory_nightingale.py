import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rtm_repair_memodaydory_nightingale as n
import torch


class DirectionSearch(unittest.TestCase):
    def test_moment_is_not_centered(self):
        x = torch.tensor([[[1.0, 2.0]], [[1.0, 4.0]]])
        self.assertEqual(n.second(x).tolist(), [[[1.0, 3.0], [3.0, 10.0]]])

    def test_smallest_direction_selection_and_ties(self):
        state = torch.diag(torch.tensor([1.0, 2.0, 3.0])).repeat(8, 1, 1)
        state[3, 1, 1] = 0.1
        query = torch.diag(torch.tensor([3.0, 2.0, 1.0])).repeat(4, 1, 1)
        query[2, 2, 2] = 0.01
        b = n.bank(state, query)
        self.assertEqual(
            n.choose(b, torch.ones(40)),
            {"basis": 16, "state": 18, "query": 24, "trained": 0},
        )
        self.assertEqual(b.writes.shape, (40, 4, 3, 2))
        self.assertEqual(float(b.writes[16, 1, 1, 1]), 1.0)
        self.assertEqual(float(b.writes[24, 2, 2, 0]), 1.0)
        self.assertEqual(float(b.writes[29, 2, 2, 1]), 1.0)
        torch.testing.assert_close(b.writes.flatten(1).norm(dim=1), torch.ones(40))

    def test_anchor_orientation(self):
        d = torch.tensor([-0.8, 0.6, 0.0], dtype=n.k.DT)
        value, vec = n.minimum((torch.eye(3, dtype=n.k.DT) - d[:, None] * d)[None])
        self.assertAlmostEqual(float(value.item()), 0.0)
        torch.testing.assert_close(vec[0], -d)

    def test_projection_preserves_other_columns_and_reference(self):
        x = torch.ones((6, 4, 3, 2), dtype=n.k.DT)
        d = torch.zeros((2, 4, 3, 2), dtype=n.k.DT)
        d[0, 0, 0, 0] = 1
        d[1, 2, :, 1] = torch.tensor([0.6, 0.8, 0.0], dtype=n.k.DT)
        s = torch.tensor([[-1, 1], [1, -1]])
        saved, cost = n.project(x, d, s)
        torch.testing.assert_close(n.read(saved, d), n.t.A * s.to(n.k.DT))
        torch.testing.assert_close(
            (saved - x)[2:].reshape(2, -1).square().sum(-1), cost
        )
        self.assertTrue(torch.equal(saved[:2], x[:2]))
        self.assertTrue(torch.equal(saved[:, 1], x[:, 1]))

    def test_mock_runs_both_mlps_and_last_residual(self):
        data = torch.arange(32, dtype=n.k.DT)[:, None] - 13.5
        stack = SimpleNamespace(
            ctx=SimpleNamespace(net=SimpleNamespace(w={n.EMBED: data})),
            prev=[None] * 3,
            nets=[None] * 3,
        )
        words = torch.tensor([[8, 13, 2], [8, 14, 2]])

        def project(net, previous, x, count):
            cache = n.k.g.cache.Cache(x, torch.zeros((len(x), 4, 3, 2), dtype=x.dtype))
            return cache, x, x

        def emit(net, h, x, u, q, state, count):
            return x * 2 + state.flatten(1).sum(-1, keepdim=True)

        d = torch.zeros((1, 4, 3, 2), dtype=n.k.DT)
        d[0, 0, 0, 0] = 1
        with (
            patch.object(n.k.t, "expand", return_value=None),
            patch.object(n.k.g, "project", side_effect=project),
            patch.object(n.k.g, "emit", side_effect=emit) as forward,
        ):
            frames = list(n.run(stack, words, torch.ones(1, dtype=n.k.DT), d, True))
        self.assertEqual([e.args[1] for e in forward.call_args_list], [0, 2, 4] * 3)
        self.assertEqual(len(frames), 2)
        self.assertEqual(frames[-1].values.tolist(), [[-n.t.A, n.t.A]])
        self.assertEqual(
            float(
                frames[-1].activations[4][1, 1, 0] - frames[-1].activations[4][0, 1, 0]
            ),
            4 * n.t.A,
        )

    def test_detect_reversed_order_at_later_site(self):
        row = {"basis": {"sq_0": 2, "sq_4": 2}}
        for name in n.METHODS[1:]:
            row[name] = {"sq_0": 1, "sq_4": 3}
        self.assertEqual(
            n.comparisons([{"total": row}])["trained"], {"lower_higher": 1}
        )
