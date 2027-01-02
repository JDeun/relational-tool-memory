import unittest

import rtm_repair_memodaydory_spool as s
import torch


class TestSpool(unittest.TestCase):
    def test_score_columns(self):
        x = torch.tensor([[-1.0, 1.0], [1.0, 1.0]])
        t = torch.tensor([[[-1, 1, -1, -1], [-1, -1, 1, 1]]]).expand(2, -1, -1)
        self.assertTrue(torch.equal(s.targets(x, t), s.cw.target(x, t) > 0))
        self.assertEqual(s.targets(x, t[:, 1:]).tolist(), [[False], [True]])

    def test_order(self):
        order = list(s.schedule())
        self.assertEqual(len(order), 42)
        self.assertEqual(
            set(order), {(r, t, k) for r in range(3) for t in s.SCOPES for k in s.MODES}
        )

    def test_bytes(self):
        self.assertEqual(s.storage({}), 0)
        self.assertEqual(
            s.storage(
                {
                    "p": torch.zeros(128, 4, dtype=torch.double),
                    "m": torch.zeros(128, dtype=torch.double),
                }
            ),
            5120,
        )

    def test_direct(self):
        old = torch.tensor([[[1, -1, 1, -1]]], dtype=torch.double)
        _, code, n = s.encode(old)
        self.assertEqual((code.tolist(), n), ([[1, -1, 1, -1]], 2))
        p = torch.tensor([[0.125, 0.25, 0.125, 0.5]], dtype=torch.double)
        x = s.score(None, None, "single", "shift", {"q": p}, old)
        self.assertEqual(x.tolist(), [[0.75, 0.25]])
        self.assertEqual(s.action(x).tolist(), [0])

    def test_update(self):
        events = torch.zeros(1, 1, 1, 256, 2, dtype=torch.uint8)
        events[..., 0] = 1
        data = {"update": events, "tools": torch.tensor([0])}
        t = -torch.ones(1, 2, 4, dtype=torch.double)
        state = {
            "p": torch.tensor([[1.0, 0, 0, 0]], dtype=torch.double),
            "mass": torch.tensor([0.75], dtype=torch.double),
        }
        q = s.amend(
            None,
            None,
            None,
            data,
            "joint",
            "shift",
            torch.tensor([[False, False]]),
            t,
            state,
        )
        self.assertEqual(q.tolist(), [[0.25, 0.75, 0.0, 0.0]])
        self.assertTrue((t == -1).all())
        self.assertEqual(s.action(q).item(), 1)
