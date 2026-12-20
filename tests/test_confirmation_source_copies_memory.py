import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_copies_memory as audit
import torch

from rtm_model.memory import RelationMemory


class CopyAudit(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(91)
            self.memory = RelationMemory().double().eval().requires_grad_(False)
        self.factory = self.enterContext(
            patch.object(audit.scope_run, "make_memory", return_value=self.memory)
        )
        self.layout = np.array([[1, 0], [2, 1], [3, 0]])
        self.answers = np.random.default_rng(9).integers(2, size=(3, 12))

    def test_group_membership_and_mass(self):
        ledgers, _ = audit._ledgers(self.layout[0], self.answers[0], 3)
        group = ledgers["group"]
        self.assertEqual([r.group for r in group[4:7]], ["O"] * 3)
        self.assertEqual([r.group for r in group[9:]], list("AAABC"))
        self.assertEqual([r.group for r in ledgers["damaged"][9:]], list("BAABC"))
        self.assertEqual(len({r.group for r in ledgers["rows"]}), 14)
        self.assertEqual(ledgers["new"], group[:4] + group[7:])
        self.assertEqual(ledgers["old"], group[:9])
        self.assertEqual([r.rejected for r in group[9:12]], [self.answers[0, 9]] * 3)
        for arm in ("group", "rows", "new", "old", "damaged"):
            rows, _, _, mass, _ = self.memory.observation_batch(ledgers[arm])
            groups = [r.group for r in rows]
            np.testing.assert_allclose(mass[0], [1 / groups.count(g) for g in groups])

    def test_batch_matches_single_ledger_reads_and_correct(self):
        with patch.object(self.memory, "correct", wraps=self.memory.correct) as correct:
            result = audit.evaluate(self.layout, self.answers)
            self.assertEqual(correct.call_count, 3)
        p = result["predictions"]
        self.assertEqual(p.shape, (3, 3, 6, 2))
        self.assertEqual(p.dtype, np.float64)
        self.assertTrue(((p > 0) & (p < 1)).all())
        self.assertTrue((result["restoreError"] < 1e-13).all())
        self.assertGreater(result["corruptedShift"].max(), 0)
        np.testing.assert_array_equal(
            result["corruptedShift"], np.abs(p[:, 1, 5] - p[:, 1, 0]).max(1)
        )
        for i in range(3):
            for j, k in enumerate((1, 3, 5)):
                ledgers, queries = audit._ledgers(self.layout[i], self.answers[i], k)
                for arm, kind in enumerate(audit.ARMS):
                    self.memory.replace_observations(
                        ledgers["group" if kind == "off" else kind]
                    )
                    state = audit.scope_run.state(self.memory)
                    if kind == "off":
                        state = state._replace(relations=state.relations * 0)
                    query = torch.tensor([queries], dtype=torch.float64)
                    expected = self.memory.read_state(state, query).sigmoid()[0]
                    np.testing.assert_allclose(
                        p[i, j, arm], expected, rtol=0, atol=1e-13
                    )
        for arm in (0, 2, 3, 4):
            np.testing.assert_allclose(p[:, 0, arm], p[:, 2, arm], rtol=0, atol=1e-13)
        self.assertFalse(np.array_equal(p[:, 0, 1], p[:, 2, 1]))

    def test_invalid_observations_fail_before_model_load(self):
        for layout, bits in (
            (self.layout + 4, self.answers),
            (self.layout.astype(float), self.answers),
            (self.layout, self.answers[:, :11]),
            (self.layout, self.answers + 2),
            (self.layout[:0], self.answers[:0]),
        ):
            with self.assertRaises(ValueError):
                audit.evaluate(layout, bits)
        self.factory.assert_not_called()
