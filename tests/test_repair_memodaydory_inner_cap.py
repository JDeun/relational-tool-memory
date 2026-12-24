"""Synthetic bounds and neighbor interference for a one-token GDP write."""

import math
import unittest

try:
    import torch
except ImportError:
    torch = None
else:
    from rtm_repair_memodaydory_delta import correction
    from rtm_repair_memodaydory_inner import Edit, factors


@unittest.skipIf(torch is None, "requires torch")
class InnerCap(unittest.TestCase):
    def test_read_bound_on_known_grouped_states(self):
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                # Two key heads, each shared by two value heads. Every state
                # is a known multiple of a matrix with Frobenius norm five.
                state = torch.tensor([[3, 0], [0, 4], [0, 0]], dtype=dtype)
                multiples = torch.arange(1, 9, dtype=dtype).reshape(2, 4)
                state = state * multiples[..., None, None]
                query = torch.tensor([[1, 0, 0], [0, 1, 0]], dtype=dtype)
                q = query.repeat_interleave(2, dim=0) / math.sqrt(1 + 1e-6)
                reads = torch.zeros(2, 4, 4, 2, dtype=dtype)
                rows = torch.arange(2)
                when = torch.tensor([2, 3])
                reads[rows, when] = torch.einsum("bndf,nd->bnf", state, q) / math.sqrt(
                    3
                )
                keys = torch.zeros(2, 4, 2, 2, 3, dtype=dtype)
                target, neighbor = torch.tensor([0, 1]), torch.tensor([1, 0])
                keys[rows, target, -1] = torch.tensor(
                    [[2, 1, 0], [0, 1, 2]], dtype=dtype
                )
                keys[rows, neighbor, -1] = query
                request = torch.tensor([30, 40], dtype=dtype).repeat(2, 4, 1)
                request[1, 3] *= 1e-4
                u, w = factors(keys, reads, Edit(0, when, target, neighbor, request))

                expected = torch.tensor([[0, 1, 0], [0, 0, 1]], dtype=dtype)
                torch.testing.assert_close(
                    u, expected.repeat_interleave(2, 0).expand_as(u)
                )
                torch.testing.assert_close((u * q).sum(-1), torch.zeros_like(multiples))
                cap = 0.05 * math.sqrt(3) * reads[rows, when].norm(dim=-1)
                update = u.unsqueeze(-1) @ w.unsqueeze(-2)
                actual = torch.linalg.matrix_norm(update)
                torch.testing.assert_close(
                    actual, torch.minimum(cap, request.norm(dim=-1))
                )
                torch.testing.assert_close(
                    torch.linalg.matrix_norm(state), 5 * multiples
                )
                self.assertTrue(
                    (actual <= 0.05 * torch.linalg.matrix_norm(state)).all()
                )
                torch.testing.assert_close(w[1, 3], request[1, 3])

    def test_degenerate_address_and_zero_read_do_not_write(self):
        for dtype in (torch.float32, torch.float64):
            keys = torch.zeros(4, 2, 1, 1, 2, dtype=dtype)
            keys[:, 0, 0, 0] = torch.tensor(
                [[1, 0], [0, 0], [2, 1e-8], [0, 1]], dtype=dtype
            )
            keys[:, 1, 0, 0, 0] = torch.tensor([1e-8, 1, 1, 1], dtype=dtype)
            read = torch.ones(4, 2, 2, 1, dtype=dtype)
            read[3, 1] = 0
            one = torch.ones(4, dtype=torch.long)
            edit = Edit(0, one, one - 1, one, torch.ones(4, 2, 1, dtype=dtype))
            u, w = factors(keys, read, edit)
            self.assertFalse(u[:3].any())
            self.assertTrue(u[3].any())
            self.assertFalse(w[3].any())
            self.assertFalse((u.unsqueeze(-1) @ w.unsqueeze(-2)).any())

    def test_later_contraction_leaks_into_protected_direction(self):
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                # Both value heads query e2. The write at token 1 points
                # along e1, but the next update contracts along (1, 1).
                q = torch.tensor([0, 1], dtype=dtype).repeat(1, 3, 1, 1)
                k = torch.tensor([[0, 1], [1, 1], [1, 1]], dtype=dtype).reshape(
                    1, 3, 1, 1, 2
                )
                reads = torch.ones(1, 3, 2, 1, dtype=dtype) / math.sqrt(2 * (1 + 1e-6))
                when = torch.tensor([1])
                request = torch.full((1, 2, 1), 0.02, dtype=dtype)
                u, w = factors(k, reads, Edit(0, when, when, when - 1, request))
                log_g = torch.zeros(1, 3, 2, dtype=dtype)
                beta = torch.zeros(1, 3, 1, 2, dtype=dtype)
                self.assertFalse(correction(q, k, log_g, beta, when, u, w).any())
                beta[0, 2, 0] = torch.tensor([0.5, 0.75], dtype=dtype)
                delta = correction(q, k, log_g, beta, when, u, w)
                self.assertFalse(delta[:, :2].any())
                expected = (
                    -0.02 * beta[0, 2, 0] / ((2 + 1e-6) * math.sqrt(2 * (1 + 1e-6)))
                )
                self.assertTrue((delta[0, 2, :, 0] < 0).all())
                torch.testing.assert_close(delta[0, 2, :, 0], expected)
