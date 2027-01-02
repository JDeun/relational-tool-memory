"""Hand controls for GUDGEON. No generated rows or model weights."""

import unittest
from fractions import Fraction

import rtm_repair_memodaydory_gudgeon_worker as worker

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_gudgeon_fit as fit
    import rtm_repair_memodaydory_gudgeon_mix as mix
    import rtm_repair_memodaydory_gudgeon_policy as policy


class Protocol(unittest.TestCase):
    def test_separation(self):
        self.assertEqual(set(worker.PHASES["fit"][0]), {"capture.npz", "training.json"})
        self.assertEqual(
            set(worker.PHASES["capture"][0]),
            {"training.json", "history.json", "prompts.json"},
        )
        self.assertFalse(worker.READ_FLAGS & worker.STATE_FLAGS)


@unittest.skipIf(torch is None, "torch")
class Transfer(unittest.TestCase):
    def test_copied_errors_and_new_measurements(self):
        # One error in four, followed by a literal copy or perfect independent read.
        examples = [[0, 0, 0]] * 3 + [[0, 1, 1]] + [[1, 1, 1]] * 3 + [[1, 0, 0]]
        d = Fraction(3, 8)
        copied = policy.checks(d, examples)
        self.assertEqual(copied[:3], [1, 0, 0])
        self.assertEqual(copied[9:], [0, 0, 1, 1])
        self.assertEqual(policy.checks(Fraction(1, 16), examples)[9:], [0] * 4)
        independent = policy.checks(d, [(u, f, u) for u, f, _ in examples])
        self.assertEqual(independent[:3], [1, 1, 1])
        self.assertEqual(independent[9:], [0, 1, 0, 1])
        with self.assertRaises(ValueError):
            policy.checks(d, examples[:4])

    def test_closed_result(self):
        x = torch.tensor(
            [[[3.0, 0.0], [0.0, 4.0], [1.0, 1.0]], [[3.0, 0.0], [0.0, 4.0], [1.0, 1.0]]]
        )
        w = torch.tensor([[[0.7, 0.2, 0.1], [0.1, 0.4, 0.5]]] * 2)
        slots = torch.tensor([[0, 1], [0, 1]])
        y, closed, delta = mix.exchange(
            x, w, w, slots, torch.tensor([1.0, 0.0]), torch.tensor([False, True])
        )
        self.assertEqual(delta.tolist(), [-0.5, 0.0])
        self.assertTrue(mix.same(x[1], y[1]))
        torch.testing.assert_close(w @ y, closed[:, 1])
        torch.testing.assert_close(w @ x, closed[:, 0])
        torch.testing.assert_close(x[:, 2], y[:, 2])

    def test_rank_and_mask(self):
        p = torch.tensor([[[1.0, 0.7, 0.6, 0.1], [1.0, 0.8, 0.1, 0.3]]])
        mask = torch.tensor([[False, True, True, True]])
        self.assertEqual(policy.distinct(p, mask).tolist(), [[2, 1]])
        with self.assertRaises(ValueError):
            policy.distinct(p, torch.tensor([[True, False, False, False]]))

    @torch.no_grad() if torch is not None else lambda f: f
    def test_context_and_train_grad_enabled(self):
        x = torch.eye(7)[None].repeat(2, 1, 1)
        mask = torch.tensor([[False, True, True, True, True, True, True]] * 2)
        z, c = policy.local_context(x, mask)
        torch.testing.assert_close(c[:, 6], z[:, 2:6].mean(1))
        labels = torch.tensor([[1.0, 0.0, 0.0, 1.0]])
        val, p, _, v = policy.train(x, mask, labels)
        self.assertEqual(val.shape, (2, 4))
        self.assertEqual(p[:, :, 0].count_nonzero(), 0)
        self.assertGreater(float(v.norm()), 0)

    def test_role_order_and_force(self):
        x = torch.tensor([[0.6, -0.9, -1.0, 1.0], [0.6, -0.9, 0.9, 0.5]])
        role = torch.tensor([[1, 0], [0, 1]])
        self.assertEqual(fit.direct(x, role, True).tolist(), [[-1.0, 1.0], [1.0, 1.0]])
        torch.testing.assert_close(
            fit.direct(x, role), torch.tensor([[-0.9, 0.6], [0.7, 0.7]])
        )
        z = torch.arange(12, dtype=torch.float64).reshape(2, 3, 2)
        fields = fit.joined(z, role, True)
        self.assertEqual(fields.shape, (2, 2, 8))
        torch.testing.assert_close(fields[0, 0, :2], z[0, 1])
        torch.testing.assert_close(fields[1, 0, 4:6], z[1, 0] * z[1, 1])
