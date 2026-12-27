"""Hand cases for SITTELLA."""

import unittest

import rtm_repair_memodaydory_sittella as a
import torch


class Hand(unittest.TestCase):
    def test_certificate(self):
        axis = torch.eye(8, dtype=a.s.DT)[0]
        z = torch.tensor(
            [
                [2.0, -2.0],
                [-3.0, 1.0],
                [0.1, -0.1],
                [-0.1, 0.1],
                [1.0, -1.0],
                [-1.0, 1.0],
            ],
            dtype=a.s.DT,
        )
        x = z[:, :, None] * axis
        signal = torch.tensor([-0.7, 0.25, 0], dtype=a.s.DT)
        reduced = a.read(x, axis, signal)
        self.assertEqual(
            reduced.stop.tolist(), [True, True, False, False, False, False]
        )
        self.assertEqual(reduced.raw[0].tolist(), [2.0, 0.0])
        self.assertTrue(
            torch.equal(
                reduced.value > 0, a.read(x, axis, signal, skip=False).value > 0
            )
        )

    def test_orientation(self):
        table = torch.tensor([[-4.0, 1.0], [-1.3, 0.1]], dtype=a.s.DT)
        r = table.new_full((2,), 0.5)
        torch.testing.assert_close(
            a.mixture(table, r, False), table.new_full((2,), -0.25)
        )
        self.assertEqual((a.mixture(table, r) > 0).tolist(), [True, False])

    def test_insert(self):
        axis = torch.eye(8, dtype=a.s.DT)[0]
        x = torch.ones(3, 2, 8, dtype=a.s.DT)
        values = x.new_tensor([1.0, -1.0, 0.0])
        y = a.insert(x, axis, x[:, 1, 0], values, 2)
        self.assertTrue(torch.equal(y[:, 1, 0], values * 2))
        self.assertTrue(torch.equal(y[:, 0], x[:, 0]))
        self.assertTrue(torch.equal(y[:, :, 1:], x[:, :, 1:]))

    def test_small(self):
        cfg, w, _ = a.s.fixture(38)
        net = a.s.Dory(cfg, w, a.s.recurrent)
        axis = torch.eye(8, dtype=a.s.DT)[3]
        train, src = a.s.sample(99, 25, axis, train=True)
        select = a.s.sample(55, 7, axis)
        f = a.fit(net, train, src, select)
        summary = a.test_one((89, axis, f), False)
        self.assertTrue(all(summary["checks"].values()))
        self.assertFalse(a.summarize([summary])["gate"])
