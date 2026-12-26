import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_copies_scale as scale
import torch

from rtm_model.memory import RelationMemory


class CopiesScale(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(81)
            self.memory = RelationMemory().double().eval().requires_grad_(False)
        self.load = self.enterContext(
            patch.object(scale.audit.scope_run, "make_memory", return_value=self.memory)
        )
        self.layout = np.array([[1, 0], [2, 1], [0, 1]])
        self.answers = np.random.default_rng(17).integers(2, size=(3, 12))

    def test_endpoints_and_only_old_source_scaled(self):
        self.assertEqual(scale.GRID, (0, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 3 / 4, 1))
        result = scale.predict(self.layout, self.answers)
        self.assertEqual(result.shape, (3, 7, 2))
        self.assertEqual(result.dtype, np.float64)
        self.assertFalse(np.array_equal(result[:, 0], result[:, -1]))
        for i in range(len(result)):
            ledgers, targets = scale.audit._ledgers(self.layout[i], self.answers[i], 3)
            queries = torch.tensor([targets], dtype=torch.float64)
            for j, factor in enumerate(scale.GRID):
                arm = "new" if j == 0 else "group"
                rows, x, y, mass, groups = self.memory.observation_batch(ledgers[arm])
                if 0 < factor < 1:
                    self.assertEqual([r.group for r in rows[4:7]], ["O"] * 3)
                    mass[0, 4:7] = factor / 3
                expected = self.memory(x, y, mass, groups, queries).sigmoid()[0]
                np.testing.assert_allclose(result[i, j], expected, rtol=0, atol=1e-13)

    def test_rejects_invalid_rows_before_loading(self):
        for layout, answers in (
            (self.layout.astype(float), self.answers),
            (self.layout + 4, self.answers),
            (self.layout, self.answers[:, :11]),
            (self.layout, self.answers + 2),
            (self.layout[:0], self.answers[:0]),
        ):
            with self.assertRaises(ValueError):
                scale.predict(layout, answers)
        self.load.assert_not_called()
