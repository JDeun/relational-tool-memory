"""Signed attention controls with both model-independent and tensor checks."""

import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodayquerysign_data as d
import rtm_repair_memodayquerysign_fit as fit
import rtm_repair_memodayquerysign_normal as normal
import rtm_repair_memodayquerysign_policy as policy
import rtm_repair_memodayquerysign_score as score
import rtm_repair_memodayquerysign_verify as verify

eq = np.testing.assert_array_equal


class QuerySignTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = d.read(9155)

    def test_evidence_labels(self):
        eq(verify._labels(self.bank), d.labels())
        signs = verify._relations(self.bank)
        eq(signs[0], signs[2])
        eq(signs[:, 0], -signs[:, 1])
        self.assertEqual((signs[0, 0] != signs[1, 0]).sum(), 32)

    def test_actual_query_only(self):
        import torch
        from rtm_repair_memodayquerysign_train import (
            QueryMemory,
            observe,
            verify_branches,
        )

        mem = QueryMemory()
        slots = torch.tensor([4, 7])
        q = torch.arange(24, dtype=torch.float32).reshape(2, 3, 2, 2)
        alone = q[:, 0]
        self.assertIs(mem(alone), alone)
        with self.assertRaises(ValueError):
            mem(alone, slots, 0)
        mem.update(
            torch.from_numpy(self.bank["left"]), torch.from_numpy(self.bank["right"][0])
        )
        eq(mem(alone, slots, 1).numpy(), -mem(alone, slots, 0).numpy())

        class Attention(torch.nn.Module):
            def chunk_gated_delta_rule(self, query, key, value, **kw):
                return query, key + value

            def forward(self, query):
                out, _state = self.chunk_gated_delta_rule(
                    query,
                    torch.ones_like(q),
                    torch.ones_like(q),
                    use_qk_l2norm_in_kernel=True,
                )
                return out.flatten(2)

        block = SimpleNamespace(linear_attn=Attention())
        col = torch.tensor([2, 1])
        row = torch.arange(2)
        with observe(block, col, lambda v: v) as positive:
            block.linear_attn(q)
        with observe(block, col, lambda v: -v) as negative:
            block.linear_attn(q)
        eq(verify_branches(positive, negative, row, col), np.zeros(4))
        negative["attention"][0, 0, 0] += 1
        self.assertEqual(verify_branches(positive, negative, row, col)[2], 1)
        eq(q.numpy(), np.arange(24).reshape(2, 3, 2, 2))

    @staticmethod
    def sample(seed):
        rng = np.random.default_rng(seed)
        v = {
            k: rng.normal(size=(64, 4, 6)).astype(np.float32)
            for k in ("x", "a", "y", "minus")
        }
        v.update(errors=np.zeros((32, 4)), check=np.zeros(2), prior=np.zeros(2))
        return v

    def test_synthetic_processing(self):
        train = self.sample(10)
        heads = fit.fit(self.bank, train)
        raw = self.sample(20)
        raw.update(direction=verify._relations(self.bank), general=np.zeros((24, 3)))
        actions = policy.combine(self.bank, heads, raw)
        result = score.grade(actions, d.labels(), raw["general"])
        flags = verify.validate(self.bank, train, heads, raw, actions, result)
        self.assertTrue(flags["reproduced"])
        self.assertTrue(flags["restored"])
        self.assertTrue(flags["general"])
        self.assertEqual(result["hits"][0, 1], 256)
        actions["pred"][0, 0, 0, 0, 0] ^= 1
        with self.assertRaises(AssertionError):
            verify.validate(self.bank, train, heads, raw, actions, result)

    def test_perturbation_rejected(self):
        train = self.sample(2)
        heads = fit.fit(self.bank, train)
        heads["a_w"][1, 1] += 0.01
        with self.assertRaises(ValueError):
            normal.check(self.bank, train, heads)
        train["errors"][1, 2] = 0.001
        with self.assertRaises(ValueError):
            fit.check_raw(train, True)
