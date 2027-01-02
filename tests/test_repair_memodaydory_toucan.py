import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rtm_repair_memodaydory_toucan as t
import torch


class OneCoordinate(unittest.TestCase):
    def test_minimum_norm_fit(self):
        matrix = torch.zeros((15, 3), dtype=t.k.DT)
        matrix[13, 0] = 2
        matrix[14, 1] = 4
        head = t.fit_sign(matrix)
        self.assertEqual(head.tolist(), [-0.5, 0.25, 0])
        self.assertEqual(t.sign(torch.zeros(1)).tolist(), [1])

    def test_half_space_preserves_already_safe_coordinates(self):
        state = torch.tensor(
            [[-2.0, -1.0], [2.0, 1.0], [1.0, -1.0], [2.0, 0.0]], dtype=t.k.DT
        )
        signs = torch.tensor([-1, 1, 1, -1])
        out, cost = t.edit(state, 1, signs, True)
        self.assertEqual(out[:, 1].tolist(), [-1.0, 1.0, t.A, -t.A])
        self.assertEqual(state[:, 1].tolist(), [-1.0, 1.0, -1.0, 0.0])
        self.assertEqual(cost["changes"], 2)
        self.assertLess(cost["edit_sq"], cost["same_input_overwrite_sq"])
        self.assertTrue(torch.equal(out[:, 0], state[:, 0]))

    def test_choose_average_and_first_tie(self):
        states = torch.ones((2, 2, 24))
        states[:, :, 7:9] = 0
        states[0, :, 0] = 0
        fake = [(j, SimpleNamespace(state=x)) for j, x in enumerate(states)]
        with patch.object(t.e, "stream", return_value=fake):
            coordinate, energy = t.choose(None, torch.zeros((2, 3)))
        self.assertEqual(coordinate, 7)
        self.assertEqual(float(energy[0]), 0.5)

    def test_preupdate_bit_and_mlp(self):
        old = t.k.g.cache.Cache(torch.zeros(1), torch.tensor([[-1.0]], dtype=t.k.DT))
        updated = old._replace(state=-old.state)

        def emit(net, h, x, u, q, state, count):
            return state * (2 if h == 0 else 1)

        def run(mode):
            return t.step(
                None, old, -old.state, torch.ones(1, dtype=t.k.DT), 0, mode, 1, None
            )

        with (
            patch.object(t.k.g, "project", return_value=(updated, None, None)),
            patch.object(t.k.g, "emit", side_effect=emit),
        ):
            cache, external, frame = run("project")
            self.assertIsNone(external)
            self.assertEqual(cache.state.item(), -t.A)
            self.assertEqual(frame.attention.item(), -t.A)
            self.assertEqual(frame.output.item(), -2 * t.A)
            self.assertEqual(frame.prediction.item(), -1)
            self.assertEqual(run("once")[2].prediction.item(), 1)

    def test_direct_bit_changes_no_matrix(self):
        state = torch.tensor([[2.0]], dtype=t.k.DT)
        cache = t.k.g.cache.Cache(torch.zeros(1), state)
        head = torch.ones(1, dtype=t.k.DT)
        with (
            patch.object(t.k.g, "project", return_value=(cache, None, None)),
            patch.object(t.k.g, "emit", return_value=state),
        ):
            _, bit, a = t.step(None, cache, -state, head, 0, "direct", 0, None)
            _, _, b = t.step(None, cache, state, head, 0, "direct", 1, bit)
            self.assertEqual(b.prediction.item(), -1)
            self.assertEqual(b.writes["changes"], 0)
            self.assertEqual(sum(t.distances(a, b).values()), 0)

    def test_pair_metrics(self):
        y = torch.tensor([-1, 1, -1, 1])
        pred = torch.tensor([-1, 1, 1, 1])
        out = t.accuracy(pred, y)
        self.assertEqual((out["hits"], out["both"]), (3, 1))

    def test_step_versus_accumulated_costs(self):
        y = torch.tensor([-1, 1])

        def toy(mode):
            for j in range(4):
                modified = mode == "project"
                value = torch.full((2, 1), float(modified))
                costs = {"changes": 2 * int(modified), "edit_sq": float(modified)}
                yield t.Frame(value, value, 2 * value, y, costs)

        data = t.compare({m: toy(m) for m in t.MODES}, y)
        row = data["3"]["project"]
        self.assertEqual((row["step_changes"], row["changes"]), (2, 8))
        self.assertEqual((row["state_sq"], row["cumulative_state_sq"]), (2, 8))
        self.assertEqual((row["output_sq"], row["cumulative_output_sq"]), (8, 32))
        self.assertEqual(row["both"], 1)
