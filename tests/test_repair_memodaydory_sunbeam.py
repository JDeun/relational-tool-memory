import unittest

import rtm_repair_memodaydory_sunbeam as u
import torch


class Decisions(unittest.TestCase):
    def test_early(self):
        p = u.m.probs(u.m.Law())
        x = torch.eye(3, dtype=u.m.D)
        a, n, state = u.sequential(x[:1].repeat(40, 1), p, 1)
        self.assertEqual(n, 9)
        self.assertEqual(state, "accept")
        self.assertEqual(a[0].item(), 1.0)
        _, n, state = u.sequential(
            torch.tensor([[1.0, 1.0, 1.0]] * 8, dtype=u.m.D), p, 2
        )
        self.assertEqual((n, state), (8, "undecided"))

    def test_reject(self):
        p = u.m.probs(u.m.Law())
        a, n, state = u.sequential(
            torch.tensor(
                [
                    [1.0, 0.01, 0.01],
                    [0.01, 1.0, 1.0],
                    [0.01, 1.0, 1.0],
                    [0.01, 1.0, 1.0],
                ],
                dtype=u.m.D,
            ),
            p,
            1,
        )
        self.assertEqual(state, "reject")
        self.assertLess(n, 4)
        torch.testing.assert_close(a, p)
