import unittest
from collections import Counter
from unittest.mock import Mock, patch

import rtm_carry_online_budget_confirmation_source_binding_channels as binding
import rtm_carry_online_budget_confirmation_source_fusion_input as m
import torch

from rtm_model.memory import RelationMemory


class FusionInput(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(163)
            cls.model = RelationMemory().double().eval().requires_grad_(False)
        rows = [
            cls.model.observation_batch(binding.observations(*case))[1:]
            for case in m.CASES
        ]
        batch = [torch.cat(v) for v in zip(*rows, strict=True)]
        query = torch.tensor(
            [[binding.descriptor(k, 1)] for k, _, _, _ in m.CASES], dtype=torch.float64
        )
        p = torch.zeros((6, 32), dtype=torch.float64)
        p[0] = cls.model(*batch, query).sigmoid().flatten()
        arms = Mock()
        arms.tolist.return_value = binding.ARMS
        cls.data = {
            "run": 5665,
            "seeds": torch.tensor(binding.SEEDS),
            "arms": arms,
            "cases": torch.tensor(m.CASES),
            "s0_probabilities": p,
            **{"s0_grouped_" + k: v for k, v in cls.model.state_dict().items()},
        }

    def test_duplicate_and_expanded_memberships(self):
        for k, a, r, c in m.CASES:
            rows = binding.observations(k, a, r, c)
            dup = m._duplicate(rows)
            self.assertEqual(len({row.identity for row in dup}), 7)
            self.assertEqual(
                Counter(row.group for row in dup), {"A": 4, "B": 2, "C": 1}
            )
            self.assertEqual(
                [(x.descriptor[4], x.rejected) for x in dup[5:]], [(0, a), (1, a ^ r)]
            )
            ext = m._expand(rows, k, r)
            self.assertEqual(len({row.identity for row in ext}), 9)
            for group, start in (("D", 0), ("E", 1)):
                self.assertEqual(
                    [(x.descriptor[4], x.rejected) for x in ext if x.group == group],
                    [(0, start), (1, start ^ r)],
                )

    def test_all_layouts_and_exact_recovery(self):
        self.assertEqual(
            m.LAYOUTS, ("base", "duplicate", "expanded", "corrupt", "restored")
        )
        experience, relation, p = m.inputs(self.data, 0)
        self.assertEqual(experience.shape, (5, 32, 32))
        self.assertEqual(relation.shape, (5, 32, 32))
        self.assertEqual(p.shape, (5, 32))
        for x in (experience, relation, p):
            self.assertEqual(x.dtype, torch.float64)
            self.assertTrue(torch.equal(x[0], x[4]))
            torch.testing.assert_close(x[1], x[0], atol=1e-12, rtol=0)
            torch.testing.assert_close(x[3], x[0, m.SWAP], atol=1e-12, rtol=0)
        self.assertTrue(torch.equal(experience[0], experience[3]))
        self.assertFalse(torch.equal(relation[0], relation[3]))
        self.assertFalse(torch.equal(relation[0], relation[2]))
        for i in (0, 19, 31):
            k, a, r, c = m.CASES[i]
            records = m._expand(binding.observations(k, a, r, c), k, r)
            e, rel, logits = binding.extract(
                self.model, records, binding.descriptor(k, 1)
            )
            for got, want in ((experience, e), (relation, rel), (p, logits.sigmoid())):
                torch.testing.assert_close(got[2, i], want[0], atol=1e-12, rtol=0)

    def test_corruption_requires_public_corrections(self):
        records = binding.observations(0, 1, 1, 0)
        other = binding.observations(0, 1, 0, 0)
        with patch.object(self.model, "correct", wraps=self.model.correct) as correct:
            changed, restored, _ = m._correct(
                self.model, records, other, binding.descriptor(0, 1)
            )
        self.assertEqual(changed, other)
        self.assertEqual(restored, records)
        self.assertEqual(
            [c.args[0].identity for c in correct.call_args_list],
            ["10", "11", "10", "11"],
        )


if __name__ == "__main__":
    unittest.main()
