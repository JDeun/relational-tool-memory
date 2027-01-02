import unittest

import rtm_repair_memodaydory_marten as m
import torch


class Storage(unittest.TestCase):
    def test_floor(self):
        v = torch.tensor(
            [0, 2**-26, 1 - 2**-15, 1.0, 1 + 2**-11, 16], dtype=torch.double
        )
        q = m.floor16(v)
        self.assertTrue(bool((q.double() <= v).all()))
        self.assertTrue(
            bool((torch.nextafter(q, torch.full_like(q, torch.inf)).double() > v).all())
        )
        with self.assertRaises(ValueError):
            m.floor16(-v)

    def test_footprint(self):
        base = m.r.Saved(
            None,
            None,
            torch.zeros(2, 4, 3, 2, dtype=torch.double),
            torch.zeros(2, 4, 3, 3, dtype=torch.double),
            torch.ones(2, 5, dtype=torch.double),
        )
        self.assertEqual(
            [m.memory(m.store(base, name)) for name in m.METHODS], [488, 520, 490, 274]
        )

    def test_same_answer_different_cache(self):
        tok = torch.tensor([[2, 3], [4, 5]])
        a = torch.tensor([[0.0, 1.0], [4.0, 3.0]])
        b = a.clone()
        b[1, 0] += 1
        out = m.metrics((tok, [(a,)]), (tok, [(b,)]))
        self.assertEqual(out, {"token_errors": 0, "state_errors": 1, "max_abs": 1.0})
