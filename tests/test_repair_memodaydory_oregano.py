"""Hand-sized checks for OREGANO using a synthetic additive recurrence."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rtm_repair_memodaydory_oregano as oregano
import torch


def stack():
    words = torch.zeros(8, 8, dtype=torch.float64)
    net = SimpleNamespace(w={"model.embed_tokens.weight": words})
    prefix = oregano.a.g.cache.Cache(
        torch.zeros(1, 3, 48, dtype=torch.float64),
        torch.zeros(1, 4, 3, 2, dtype=torch.float64),
    )
    return SimpleNamespace(
        ctx=SimpleNamespace(net=net), prev=(prefix,) * 3, nets=(net,) * 3
    )


def project(net, previous, x, counter):
    return previous._replace(state=previous.state + 1), None, None


def emit(net, layer, x, u, r, state, counter):
    return x + state[:, 0, 0, 0, None]


class OreganoTest(unittest.TestCase):
    def test_only_five_strided_entries_change(self):
        matrix = torch.arange(48, dtype=torch.float64).reshape(2, 4, 3, 2)
        before = matrix.clone()
        rows = [[-1, -2, -3, -4, -5], [100, 101, 102, 103, 104]]
        oregano.store(matrix, rows)
        self.assertEqual(oregano.read(matrix), rows)
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                before[i, j // 2, 0, j % 2] = value
        self.assertTrue(torch.equal(matrix, before))

    def test_current_emit_and_next_projection_use_overwrite(self):
        model = stack()
        caches = oregano.a.initial(model, 1)
        with patch.multiple(oregano.a.g, project=project, emit=emit):
            x, caches = oregano.step(model, caches, 4, 2, lambda _: [[7, 0, 0, 0, 0]])
            y, _ = oregano.step(model, caches, 5)
        self.assertEqual(x.tolist(), [[1 + 7 + 1] * 8])
        self.assertEqual(y.tolist(), [[2 + 8 + 2] * 8])

    def test_suffix_changes_but_clean_replay_recovers(self):
        data = {
            "seed": 1765103,
            "roles": [0, 1, 2, 0, 0, 1, 2],
            "signs": [1] * 7,
            "rates": ["3/4", "1/2", "1/2", "3/4", "1/2", "1/2", "1/2"],
            "marker": "1/2",
            "linked": [["1/2"] * 2] * 2,
            "port": 0,
        }
        # Two agreeing X signals, no Y information, and all ports uninformative.
        table = [[0, 1] + [2] * 13]
        frozen = {"q": "1/3", "policies": {"pooled": table}}
        with (
            patch.object(oregano.a.t, "make", return_value=stack()) as make,
            patch.multiple(oregano.a.g, project=project, emit=emit),
            patch.object(oregano.p, "HIST", [(1, -1, -1, 1, -1)]),
        ):
            result = oregano.verify(data, frozen)
        make.assert_called_once_with(1765203)
        for name in ("layer0", "layer2", "layer4"):
            self.assertEqual(result["policies"][name], table)
            checks = result["checks"][name]
            self.assertEqual(checks["undo_output"], 0)
            self.assertEqual(checks["undo_state"], 0)
            for token in ("6", "7"):
                effect = checks["suffix"][token]
                self.assertEqual(effect["changed"], 1)
                self.assertAlmostEqual(effect["max_abs"], 2 - math.log(3))
